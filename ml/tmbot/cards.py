"""The static card table: one row of features per card, exported from the game engine."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tmbot.harness import REPO_ROOT

TAGS = (
    "building", "space", "science", "power", "earth", "jovian", "venus", "plant", "microbe",
    "animal", "city", "moon", "mars", "crime", "wild", "event", "clone",
)
CARD_TYPES = (
    "event", "active", "automated", "prelude", "corporation", "ceo", "standard_project", "standard_action", "proxy",
)
CARD_KINDS = ("project", "corporation", "prelude", "ceo", "standardProject", "standardAction")
VP_KINDS = ("resources", "tags", "special", "other")
RESOURCE_TYPES = ("Animal", "Microbe", "Floater", "Science", "Fighter", "Asteroid", "Camp")
UNITS = ("megacredits", "steel", "titanium", "plants", "energy", "heat")

PAD = 0
UNKNOWN = 1


def _one_hot(value: str | None, vocabulary: Sequence[str]) -> list[float]:
    return [1.0 if value == v else 0.0 for v in vocabulary]


def _one_hot_with_other(value: str | None, vocabulary: Sequence[str]) -> list[float]:
    if value is None:
        return [0.0] * (len(vocabulary) + 1)
    hits = [1.0 if value == v else 0.0 for v in vocabulary]
    hits.append(0.0 if any(hits) else 1.0)
    return hits


def _bound(value: float | None, scale: float, offset: float = 0.0) -> list[float]:
    """A present flag and the scaled value, so absent and zero differ."""
    return [0.0, 0.0] if value is None else [1.0, (value + offset) / scale]


def card_features(record: dict[str, Any]) -> list[float]:
    """Turns one exported card record into a fixed-length feature list, roughly in [0, 1]."""
    req = record["requirements"]
    tags = [record["tags"].count(t) for t in TAGS]
    tag_discounts = record.get("tagDiscounts") or {}
    req_tags = req.get("tagCounts") or {}
    triggers = record.get("triggers") or {}
    trigger_tags = set(triggers.get("triggerTags") or ())
    action_summary = record.get("actionSummary") or {}
    features = [
        record["cost"] / 30,
        *_one_hot(record["type"], CARD_TYPES),
        *_one_hot(record["kind"], CARD_KINDS),
        *tags,
        (record.get("victoryPoints") or 0) / 5,
        *_one_hot(record.get("victoryPointsKind"), VP_KINDS),
        float(record.get("vpPer") or 0.0),
        *_one_hot_with_other(record.get("resourceType"), RESOURCE_TYPES),
        1.0 if record.get("hasAction") else 0.0,
        (record.get("cardDiscount") or 0) / 5,
        (record.get("startingMegaCredits") or 0) / 60,
        *_bound(req.get("oxygenMin"), 14), *_bound(req.get("oxygenMax"), 14),
        *_bound(req.get("temperatureMin"), 38, 30), *_bound(req.get("temperatureMax"), 38, 30),
        *_bound(req.get("oceansMin"), 9), *_bound(req.get("oceansMax"), 9),
        *_bound(req.get("venusMin"), 30), *_bound(req.get("venusMax"), 30),
        req["tags"] / 3, req["other"] / 3,
        *(record["production"][u] / 5 for u in UNITS),
        *(record["stock"][u] / 10 for u in UNITS),
        record["tr"] / 3, record["temperature"] / 3, record["oxygen"] / 2, record["venus"] / 3,
        record["oceans"] / 2, record["cities"], record["greeneries"], record["drawCards"] / 3,
        # v3 semantic features: global/tag discounts, specific tag requirements, VP tag, triggers, action summary.
        (record.get("globalDiscount") or 0) / 4,
        *((tag_discounts.get(t) or 0) / 4 for t in TAGS),
        *((req_tags.get(t) or 0) / 5 for t in TAGS),
        *_one_hot(record.get("vpTag"), TAGS),
        1.0 if triggers.get("onCardPlayed") else 0.0,
        1.0 if triggers.get("onTilePlaced") else 0.0,
        1.0 if triggers.get("onResourceAdded") else 0.0,
        1.0 if triggers.get("onGlobalParam") else 0.0,
        1.0 if triggers.get("onStandardProject") else 0.0,
        (triggers.get("globalReqBonus") or 0) / 2,
        *(1.0 if t in trigger_tags else 0.0 for t in TAGS),
        1.0 if action_summary.get("drawsCard") else 0.0,
        1.0 if action_summary.get("addsResourceHere") else 0.0,
        1.0 if action_summary.get("addsResourceOther") else 0.0,
        1.0 if action_summary.get("addsAnimal") else 0.0,
        1.0 if action_summary.get("addsMicrobe") else 0.0,
        1.0 if action_summary.get("addsFloater") else 0.0,
        1.0 if action_summary.get("raisesGlobal") else 0.0,
        1.0 if action_summary.get("gainsMc") else 0.0,
        1.0 if action_summary.get("isEngineCard") else 0.0,
    ]
    return [float(x) for x in features]


class CardTable:
    """Maps card names to dense ids and holds one feature row per id.

    Id 0 is padding and id 1 stands for any card the table does not know.
    """

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.names = [record["name"] for record in records]
        self._ids = {name: i + 2 for i, name in enumerate(self.names)}
        rows = [card_features(record) for record in records]
        width = len(rows[0]) if rows else 0
        self.features = np.zeros((len(rows) + 2, width), dtype=np.float32)
        if rows:
            self.features[2:] = np.asarray(rows, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.names) + 2

    def id(self, name: str | None) -> int:
        if name is None:
            return PAD
        return self._ids.get(name, UNKNOWN)

    @classmethod
    def load(cls, path: Path) -> "CardTable":
        return cls(json.loads(Path(path).read_text()))

    @classmethod
    def export(cls, path: Path, repo_root: Path = REPO_ROOT) -> "CardTable":
        """Exports the card table from the engine to `path` and loads it."""
        subprocess.run(
            ["npx", "tsx", "src/server/harness/exportCards.ts", str(Path(path).resolve())],
            cwd=repo_root, check=True, capture_output=True,
        )
        return cls.load(path)
