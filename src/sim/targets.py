from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path
from typing import Any, Mapping

from .config import (
    ARTIFACT_ROOT,
    ConfigurationError,
    load_json,
    require_keys,
    require_positive_number,
    resolve_artifact_path,
)


@dataclass(frozen=True)
class BaselineTableSpec:
    path: Path
    manifest_path: Path
    scene_column: str
    views_column: str
    fps_column: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], scope: str) -> "BaselineTableSpec":
        names = ("path", "manifest_path", "scene_column", "views_column", "fps_column")
        require_keys(value, names, scope)
        return cls(
            path=resolve_artifact_path(str(value["path"])),
            manifest_path=resolve_artifact_path(str(value["manifest_path"])),
            scene_column=str(value["scene_column"]),
            views_column=str(value["views_column"]),
            fps_column=str(value["fps_column"]),
        )

    def load(self) -> dict[str, tuple[int, float]]:
        with self.path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        result: dict[str, tuple[int, float]] = {}
        for row in rows:
            scene = row[self.scene_column]
            if scene in result:
                raise ConfigurationError(f"duplicate scene {scene!r} in {self.path}")
            views = int(row[self.views_column])
            fps = float(row[self.fps_column])
            if views <= 0 or fps <= 0:
                raise ConfigurationError(f"invalid baseline row for {scene!r} in {self.path}")
            result[scene] = (views, fps)
        if not result:
            raise ConfigurationError(f"empty baseline table: {self.path}")
        return result


@dataclass(frozen=True)
class EvaluationTargetSpec:
    target_variant: str
    target_speedup_over_degs: float
    scene_aggregation: str
    cross_scene_aggregation: str
    orin: BaselineTableSpec
    degs: BaselineTableSpec

    @classmethod
    def load(cls, path: Path | None = None) -> "EvaluationTargetSpec":
        source = path or ARTIFACT_ROOT / "evaluation" / "targets.json"
        value = load_json(source)
        require_keys(
            value,
            (
                "schema_version",
                "target_variant",
                "target_speedup_over_degs",
                "scene_aggregation",
                "cross_scene_aggregation",
                "orin",
                "degs",
            ),
            "targets",
        )
        if value["scene_aggregation"] != "median_frame_interval_to_fps":
            raise ConfigurationError("unsupported target scene aggregation")
        if value["cross_scene_aggregation"] != "geometric_mean":
            raise ConfigurationError("unsupported target cross-scene aggregation")
        return cls(
            target_variant=str(value["target_variant"]),
            target_speedup_over_degs=require_positive_number(
                value["target_speedup_over_degs"], "target_speedup_over_degs"
            ),
            scene_aggregation=str(value["scene_aggregation"]),
            cross_scene_aggregation=str(value["cross_scene_aggregation"]),
            orin=BaselineTableSpec.from_mapping(value["orin"], "targets.orin"),
            degs=BaselineTableSpec.from_mapping(value["degs"], "targets.degs"),
        )

