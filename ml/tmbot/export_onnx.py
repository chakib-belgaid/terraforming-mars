"""Exports a saved model to ONNX, for runtimes without MLX or PyTorch (onnxruntime, browsers, phones).

    python -m tmbot.export_onnx models/mix-1                 # writes models/mix-1/model.onnx
    python -m tmbot.export_onnx models/mix-1 --out tmbot.onnx

The graph takes the arrays `StateEncoder` and `ChoiceEncoder` produce, each with a leading
decision axis (`batch`): `state_*`, `choice_*` (whose second axis is the decision's choices,
`choices`), `prompt` and `choice_mask` (1 for a real choice, 0 for padding). Integer inputs are
int32. It returns `logits` `[batch, choices]` and `value` `[batch, 3]`: the win logit, the VP
margin / 20, and the normalized rank logit. src/server/bots/Encoder.ts builds the same inputs in
TypeScript. Needs the `torch` extra: `uv sync --extra torch`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import numpy as np
import onnx
import onnxruntime
import torch

from tmbot.cards import CardTable
from tmbot.encode import PHASES, ChoiceEncoder, StateEncoder
from tmbot.torch_model import PolicyValueNet, load

# The fewest fields the encoders read: no players, tiles, cards or milestones.
BLANK_OBSERVATION = {
    "generation": 1, "temperature": -30, "oxygen": 0, "oceans": 0, "venus": 0, "deckSize": 0,
    "phase": PHASES[0], "players": [], "board": [], "milestones": [], "awards": [], "hand": [], "preludes": [],
}


def example_inputs(cards: CardTable, batch: int = 2, choices: int = 3) -> dict[str, np.ndarray]:
    """Inputs with the graph's names, dtypes and shapes; the values are those of a blank decision."""
    state = StateEncoder(cards).encode(BLANK_OBSERVATION)
    row = ChoiceEncoder(cards).encode([{"label": "Pass", "response": None}])
    inputs = {f"state_{k}": np.stack([v] * batch) for k, v in state.items()}
    inputs.update({f"choice_{k}": np.stack([np.repeat(v, choices, axis=0)] * batch) for k, v in row.items()})
    inputs["prompt"] = np.zeros(batch, dtype=np.int32)
    inputs["choice_mask"] = np.ones((batch, choices), dtype=np.float32)
    return {k: v.astype(np.int32) if np.issubdtype(v.dtype, np.integer) else v for k, v in inputs.items()}


def strip_metadata(proto: onnx.ModelProto) -> None:
    """Removes the exporter's metadata, whose stack traces hold the exporting machine's file paths."""
    graph = proto.graph
    for item in [proto, graph, *graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer]:
        del item.metadata_props[:]


def export(model: PolicyValueNet, cards: CardTable, out: Path) -> None:
    """Writes `model` to `out` as ONNX with dynamic `batch` and `choices` axes, without the exporter's metadata."""
    inputs = example_inputs(cards)
    batch = torch.export.Dim("batch")
    choices = torch.export.Dim("choices")
    shapes = {
        name: {0: batch, 1: choices} if name.startswith("choice_") else {0: batch}
        for name in inputs
    }
    tensors = {name: torch.from_numpy(value) for name, value in inputs.items()}
    # Passed by keyword: `torch.onnx.export` reads a dict at the end of `args` as keyword arguments.
    program = torch.onnx.export(
        model.cpu().eval(), (), kwargs={"batch": tensors}, dynamo=True, dynamic_shapes={"batch": shapes},
        input_names=list(inputs), output_names=["logits", "value"],
    )
    proto = program.model_proto
    strip_metadata(proto)
    onnx.save(proto, str(out))


def check(model: PolicyValueNet, out: Path, inputs: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """The largest absolute differences between onnxruntime and PyTorch on `inputs`, for logits of real choices and values."""
    session = onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    feed = {k: v.astype(np.int32) if np.issubdtype(v.dtype, np.integer) else v for k, v in inputs.items()}
    logits, value = session.run(["logits", "value"], {i.name: feed[i.name] for i in session.get_inputs()})
    with torch.no_grad():
        expected_logits, expected_value = model.cpu()({k: torch.from_numpy(v) for k, v in feed.items()})
    mask = feed["choice_mask"] > 0
    return (float(np.abs(logits - expected_logits.numpy())[mask].max()),
            float(np.abs(value - expected_value.numpy()).max()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="a model directory from either backend")
    parser.add_argument("--out", type=Path, help="default: model.onnx in the model directory")
    args = parser.parse_args()
    out = args.out or args.model / "model.onnx"
    model, cards = load(args.model)
    export(model, cards, out)
    inputs = example_inputs(cards, batch=3, choices=7)
    logit_diff, value_diff = check(model, out, inputs)
    print(f"wrote {out}: onnxruntime matches PyTorch to {max(logit_diff, value_diff):.1e}")


if __name__ == "__main__":
    main()
