"""Warm-starts `PolicyValueNet v4` from a v3 checkpoint via weight surgery and ONNX distillation.

    python -m tmbot.warmstart --teacher ml/models/v3-ppo-pilot-i6 --out ml/models/v4-init \\
        --work ml/runs/v4-warmstart --games 1200 --workers 10 --epochs 2 --lr 1.5e-4

Steps:
1. Weight transfer (`transfer_v3_to_v4`): copies all shape-identical v3 weights verbatim, widens
   the 4 v4 feature projections (zero-initializing newly appended feature columns and shifting
   `tab_pool` in `player_proj`), widens `mem_role` (`3 -> 4`), and initializes `board_mem_norm`
   at a small scale (`0.05`) so `board_mem` starts non-disruptive while receiving full gradients.
2. Distillation rollouts (`generate_distill`): plays `games` across parallel workers with the
   teacher ONNX model (`OnnxModelPolicy`) against itself and a diverse opponent field, logging
   only teacher decisions and exact game outcomes.
3. Supervised calibration (`torch_train.train`): fine-tunes the transferred v4 checkpoint on the
   encoded v4 shards so `board_mem` and all new v4 features calibrate before PPO RL.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.numpy import load_file
import torch

from tmbot.cards import CardTable, refresh_cards
from tmbot.dataset import build
from tmbot.encode import AWARD_FEATURES, CHOICE_FEATURES, GLOBAL_FEATURES, PLAYER_FEATURES
from tmbot.harness import Harness
from tmbot.model import ModelConfig
from tmbot.play import OnnxModelPolicy, opponent_seat, seatings
from tmbot.rl import (
    DEFAULT_V2_ANCHOR,
    V4_DRAFT_WEIGHT,
    V4_SIZE_WEIGHTS,
    RolloutJob,
    _opponent_label,
    parse_size_weights,
    plan_rollout_jobs,
    rollout_coverage_summary,
    trainer,
)
from tmbot.torch_model import PolicyValueNet as TorchPolicyValueNet
from tmbot.torch_model import save as torch_save

V3_GLOBAL_FEATURES = 68
V3_PLAYER_FEATURES = 46
V3_AWARD_FEATURES = 8
V3_CHOICE_FEATURES = 111
V3_MEM_ROLES = 3
AWARD_PREFIX_WIDTH = 32 + 16  # award embedding (32) + owner embedding (16)

V4_NEW_KEYS = frozenset({
    "state_encoder.board_mem_proj.weight",
    "state_encoder.board_mem_proj.bias",
    "state_encoder.board_mem_norm.weight",
    "state_encoder.board_mem_norm.bias",
})

DISTILL_SEED = 700_000_000


def transfer_v3_to_v4(
    src_dir: Path,
    out_dir: Path,
    *,
    board_mem_scale: float = 0.05,
    seed: int = 0,
    refresh_cards_on_copy: bool = False,
) -> dict[str, Any]:
    """Transfers weights from a v3 checkpoint directory into a valid v4 checkpoint at `out_dir`."""
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    cards_path = src_dir / "cards.json"
    config = ModelConfig.load(src_dir / "config.json")
    cards = CardTable.load(cards_path)
    src_weights = load_file(str(src_dir / "model.safetensors"))

    torch.manual_seed(seed)
    dst_model = TorchPolicyValueNet(config, cards.features)
    dst_state = dst_model.state_dict()

    src_keys = set(src_weights.keys())
    dst_keys = set(dst_state.keys())
    extra_src = sorted(src_keys - dst_keys)
    if extra_src:
        raise ValueError(f"source checkpoint has keys absent from v4 model: {extra_src}")
    missing_src = dst_keys - src_keys
    if missing_src != V4_NEW_KEYS:
        raise ValueError(
            f"unexpected key difference between source and v4 model: "
            f"missing={sorted(missing_src)}, expected={sorted(V4_NEW_KEYS)}"
        )

    d = config.dim
    merged: dict[str, torch.Tensor] = {}
    exact_copied = 0
    widened: list[str] = []
    initialized_new: list[str] = []

    for key, dst_tensor in dst_state.items():
        if key in V4_NEW_KEYS:
            val = dst_tensor.detach().clone()
            if key == "state_encoder.board_mem_norm.weight":
                val.fill_(board_mem_scale)
            elif key == "state_encoder.board_mem_norm.bias":
                val.zero_()
            merged[key] = val
            initialized_new.append(key)
            continue

        src_tensor = torch.from_numpy(src_weights[key].copy()).to(dtype=dst_tensor.dtype)
        if tuple(src_tensor.shape) == tuple(dst_tensor.shape):
            merged[key] = src_tensor
            exact_copied += 1
            continue

        out = torch.zeros_like(dst_tensor)
        if key == "state_encoder.global_proj.weight":
            if tuple(src_tensor.shape) != (d, V3_GLOBAL_FEATURES) or tuple(dst_tensor.shape) != (d, GLOBAL_FEATURES):
                raise ValueError(f"{key}: unexpected shapes src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")
            out[:, :V3_GLOBAL_FEATURES] = src_tensor
        elif key == "state_encoder.player_proj.weight":
            expected_src = (d, V3_PLAYER_FEATURES + d)
            expected_dst = (d, PLAYER_FEATURES + d)
            if tuple(src_tensor.shape) != expected_src or tuple(dst_tensor.shape) != expected_dst:
                raise ValueError(f"{key}: unexpected shapes src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")
            # `player_proj` consumes concat([s["players"], tab_pool]), so shift `tab_pool` past the 3 new player features.
            out[:, :V3_PLAYER_FEATURES] = src_tensor[:, :V3_PLAYER_FEATURES]
            out[:, PLAYER_FEATURES:] = src_tensor[:, V3_PLAYER_FEATURES:]
        elif key == "state_encoder.award_proj.weight":
            v3_w = AWARD_PREFIX_WIDTH + V3_AWARD_FEATURES
            v4_w = AWARD_PREFIX_WIDTH + AWARD_FEATURES
            if tuple(src_tensor.shape) != (d, v3_w) or tuple(dst_tensor.shape) != (d, v4_w):
                raise ValueError(f"{key}: unexpected shapes src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")
            out[:, :v3_w] = src_tensor
        elif key == "choice_encoder.numeric.weight":
            if tuple(src_tensor.shape) != (d, V3_CHOICE_FEATURES) or tuple(dst_tensor.shape) != (d, CHOICE_FEATURES):
                raise ValueError(f"{key}: unexpected shapes src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")
            out[:, :V3_CHOICE_FEATURES] = src_tensor
        elif key == "state_encoder.mem_role.weight":
            if tuple(src_tensor.shape) != (V3_MEM_ROLES, d) or tuple(dst_tensor.shape) != (4, d):
                raise ValueError(f"{key}: unexpected shapes src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")
            out[:V3_MEM_ROLES, :] = src_tensor
        else:
            raise ValueError(f"unexpected shape mismatch for {key}: src={tuple(src_tensor.shape)} dst={tuple(dst_tensor.shape)}")

        merged[key] = out
        widened.append(key)

    dst_model.load_state_dict(merged, strict=True)
    torch_save(dst_model, cards_path, out_dir)
    cards_refreshed = False
    if refresh_cards_on_copy:
        cards_refreshed, _ = refresh_cards(out_dir)

    return {
        "exact_copied": exact_copied,
        "widened": sorted(widened),
        "initialized_new": sorted(initialized_new),
        "total_keys": len(dst_state),
        "total_params": sum(p.numel() for p in dst_model.parameters()),
        "cards_refreshed": cards_refreshed,
    }


class RecordingOnnxPolicy:
    """Plays via `OnnxModelPolicy` and writes each teacher decision to a harness-format JSONL log."""

    def __init__(self, teacher_dir: Path, log: Any, temperature: float = 0.0, seed: int = 0) -> None:
        self.policy = OnnxModelPolicy(teacher_dir, temperature=temperature, seed=seed)
        self.log = log

    def __call__(self, decision: Mapping[str, Any]) -> int:
        choice = self.policy(decision)
        self.log.write(json.dumps({"type": "decision", "decision": decision, "choice": choice}) + "\n")
        return choice


def play_onnx_distill(
    teacher_dir: Path,
    games: int,
    seed: int,
    opponent: str,
    out_path: Path,
    temperature: float = 0.0,
    expansions: str = "corpera",
    players: int = 2,
    draft: bool = False,
    boards: Sequence[str] = ("tharsis",),
) -> int:
    """Plays `games` games with an ONNX teacher (`teacher_dir`) and records teacher decisions + results."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    with gzip.open(out_path, "wt") as log:
        teacher = RecordingOnnxPolicy(Path(teacher_dir), log, temperature=temperature, seed=seed)
        if opponent == "self":
            sessions = [(["stdio"] * players, {seat: teacher for seat in range(players)}, games, seed)]
        else:
            other_seat, other_policy = opponent_seat(opponent)
            sessions = []
            first_seed = seed
            for table, (seats, policies, _) in enumerate(seatings(players, other_seat, teacher, other_policy)):
                count = games // players + (1 if table >= players - games % players else 0)
                sessions.append((seats, policies, count, first_seed))
                first_seed += count
        for seats, policies, count, first_seed in sessions:
            if count <= 0:
                continue
            with Harness(
                seats=seats, games=count, seed=first_seed, expansions=(expansions,), draft=draft,
                boards=boards, observe=True,
            ) as harness:
                for result in harness.play(policies):
                    log.write(json.dumps({"type": "result", "result": result}) + "\n")
                    finished += bool(result["finished"])
    return finished


def generate_distill(
    teacher_dir: Path,
    out_dir: Path,
    games: int,
    workers: int,
    first_seed: int,
    temperature: float,
    opponents: Sequence[str],
    expansions: str,
    players: Sequence[int],
    draft: bool,
    boards: Sequence[str],
    draft_mix: bool = True,
    draft_weight: float = V4_DRAFT_WEIGHT,
    size_weights: Mapping[int, float] | None = None,
) -> list[Path]:
    """Generates ONNX-teacher distillation logs in parallel using `plan_rollout_jobs`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = plan_rollout_jobs(
        games, workers, first_seed, opponents, players, draft, draft_mix,
        draft_weight=draft_weight, size_weights=size_weights,
    )
    print(f"distill rollout plan: {rollout_coverage_summary(jobs)}", flush=True)

    path_by_seed: dict[int, Path] = {}
    for job in jobs:
        label = _opponent_label(job.opponent)
        mode = "d" if job.draft else "nd"
        path_by_seed[job.seed] = out_dir / f"distill-{job.seed:08d}-{label}-{job.players}p-{mode}.jsonl.gz"

    def _run_job(job: RolloutJob) -> tuple[int, Path]:
        path = path_by_seed[job.seed]
        cmd = [
            sys.executable, "-m", "tmbot.warmstart", "--worker-distill",
            "--teacher", str(teacher_dir), "--games", str(job.games), "--seed", str(job.seed),
            "--opponent", job.opponent, "--out", str(path), "--temperature", str(temperature),
            "--expansions", expansions, "--players", str(job.players), "--boards", ",".join(boards),
            *(["--draft"] if job.draft else []),
        ]
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        _, errors = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"distill worker failed ({job}):\n{errors}")
        return job.seed, path

    launch_order = sorted(jobs, key=lambda j: (-(j.games * j.players), j.seed))
    max_workers = max(1, min(workers, len(launch_order))) if launch_order else 1
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_job, job) for job in launch_order]
        try:
            for fut in as_completed(futures):
                fut.result()
        except Exception:
            for fut in futures:
                fut.cancel()
            raise

    return [path_by_seed[job.seed] for job in jobs]


def run_warmstart(
    teacher_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    games: int = 1200,
    workers: int = 10,
    epochs: int = 2,
    batch_size: int = 512,
    learning_rate: float = 1.5e-4,
    temperature: float = 0.0,
    seed: int = DISTILL_SEED,
    opponents: Sequence[str] = ("self", "self", "heuristic", "engine", "rush"),
    expansions: str = "corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?",
    players: Sequence[int] = (2, 3, 4, 5),
    draft: bool = True,
    draft_mix: bool = True,
    draft_weight: float = V4_DRAFT_WEIGHT,
    size_weights: Mapping[int, float] | None = None,
    boards: Sequence[str] = ("tharsis",),
    backend: str = "torch",
    amp: bool = True,
    board_mem_scale: float = 0.05,
    from_scratch: bool = False,
    refresh_cards_on_init: bool = False,
    keep_raw: bool = False,
) -> dict[str, Any]:
    """Builds a v4 warm-start checkpoint by optional v3 weight transfer + ONNX distillation."""
    teacher_dir = Path(teacher_dir)
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    init_dir: Path | None = None
    transfer_info: dict[str, Any] | None = None
    if not from_scratch:
        init_dir = work_dir / "transferred"
        if init_dir.exists():
            shutil.rmtree(init_dir)
        transfer_info = transfer_v3_to_v4(
            teacher_dir, init_dir, board_mem_scale=board_mem_scale, seed=seed,
            refresh_cards_on_copy=refresh_cards_on_init,
        )
        print(f"transfer_v3_to_v4: {transfer_info}", flush=True)

    raw_dir = work_dir / "raw"
    shards_dir = work_dir / "shards"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    if shards_dir.exists():
        shutil.rmtree(shards_dir)

    logs = generate_distill(
        teacher_dir, raw_dir, games, workers, seed, temperature, opponents, expansions, players, draft,
        boards, draft_mix=draft_mix, draft_weight=draft_weight,
        size_weights=size_weights if size_weights is not None else V4_SIZE_WEIGHTS,
    )
    cards_src = (init_dir / "cards.json") if init_dir is not None else (teacher_dir / "cards.json")
    cards = CardTable.load(cards_src)
    writer = build(logs, shards_dir, cards)
    shutil.copy(cards_src, shards_dir / "cards.json")
    total_samples = sum(len(np.load(p)["target"]) for p in writer.paths)
    print(
        f"encoded {total_samples} distillation samples in {len(writer.paths)} shards "
        f"(skipped {writer.skipped})",
        flush=True,
    )

    fine_tune = trainer(backend)
    train_kwargs: dict[str, Any] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "init": init_dir,
        "validation": 0.05,
    }
    if backend == "torch":
        train_kwargs["amp"] = amp
    metrics = fine_tune(shards_dir, out_dir, **train_kwargs)

    if not keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)

    summary = {
        "teacher": str(teacher_dir),
        "out": str(out_dir),
        "from_scratch": from_scratch,
        "transfer": transfer_info,
        "games": games,
        "samples": total_samples,
        "shards": len(writer.paths),
        "skipped": writer.skipped,
        "opponents": list(opponents),
        "players": list(players),
        "boards": list(boards),
        "draft": draft,
        "draft_mix": draft_mix,
        "draft_weight": draft_weight,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "metrics": metrics,
    }
    (work_dir / "warmstart_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True, help="source v3 model directory with model.onnx + safetensors")
    parser.add_argument("--out", type=Path, required=True, help="output model dir (or .jsonl.gz under --worker-distill)")
    parser.add_argument("--work", type=Path, default=None, help="working directory for transferred weights and shards")
    parser.add_argument("--transfer-only", action="store_true", help="only perform v3->v4 weight transfer and exit")
    parser.add_argument("--worker-distill", action="store_true", help="internal worker mode: play one ONNX distill job")
    parser.add_argument("--from-scratch", action="store_true", help="skip v3 weight transfer and train v4 from scratch")
    parser.add_argument("--games", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=DISTILL_SEED)
    parser.add_argument("--opponent", default="self", help="single opponent used in --worker-distill mode")
    parser.add_argument(
        "--opponents",
        default="",
        help="comma-separated opponents for distillation (default: self,self,heuristic,engine,rush + v2 anchor)",
    )
    parser.add_argument("--v2-anchor", type=Path, default=None, help="optional ONNX v2 anchor added to default opponents")
    parser.add_argument("--expansions", default="corpera,prelude,prelude2,venus?,colonies?,turmoil?,promo?")
    parser.add_argument("--players", type=lambda text: tuple(int(n) for n in text.split(",")), default=(2, 3, 4, 5))
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--draft-mix", action="store_true")
    parser.add_argument("--draft-weight", type=float, default=V4_DRAFT_WEIGHT)
    parser.add_argument("--size-weights", default="2:1.0,3:1.8,4:2.0,5:1.4")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",))
    parser.add_argument("--backend", choices=("mlx", "torch"), default="torch")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--board-mem-scale", type=float, default=0.05)
    parser.add_argument("--refresh-cards", action="store_true")
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    if args.worker_distill:
        play_onnx_distill(
            args.teacher, args.games, args.seed, args.opponent, args.out,
            temperature=args.temperature, expansions=args.expansions,
            players=args.players[0], draft=args.draft, boards=args.boards,
        )
        return

    if args.transfer_only:
        info = transfer_v3_to_v4(
            args.teacher, args.out, board_mem_scale=args.board_mem_scale,
            seed=args.seed, refresh_cards_on_copy=args.refresh_cards,
        )
        print(json.dumps(info, indent=2))
        return

    if args.opponents:
        opponents = tuple(s.strip() for s in args.opponents.split(",") if s.strip())
    else:
        anchor = args.v2_anchor if args.v2_anchor is not None else (
            DEFAULT_V2_ANCHOR if (DEFAULT_V2_ANCHOR / "model.onnx").exists() else None
        )
        opponents = ("self", "self", "heuristic", "engine", "rush", *(
            (f"onnx:{anchor}",) if anchor is not None and (anchor / "model.onnx").exists() else ()
        ))

    work_dir = args.work if args.work is not None else args.out.parent / f"{args.out.name}-work"
    size_weights = parse_size_weights(args.size_weights) if args.size_weights else None
    summary = run_warmstart(
        args.teacher, args.out, work_dir,
        games=args.games, workers=args.workers, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, temperature=args.temperature, seed=args.seed,
        opponents=opponents, expansions=args.expansions, players=args.players,
        draft=args.draft, draft_mix=args.draft_mix, draft_weight=args.draft_weight,
        size_weights=size_weights, boards=args.boards, backend=args.backend, amp=args.amp,
        board_mem_scale=args.board_mem_scale, from_scratch=args.from_scratch,
        refresh_cards_on_init=args.refresh_cards, keep_raw=args.keep_raw,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
