from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import ARTIFACT_ROOT, ConfigurationError, load_json, require_keys


@dataclass(frozen=True)
class Variant:
    id: str
    backend: str
    dynamic_loading: bool
    bit_rendering: bool
    role: str

    @property
    def feature_count(self) -> int:
        return int(self.dynamic_loading) + int(self.bit_rendering)


@dataclass(frozen=True)
class AblationSpec:
    variants: tuple[Variant, ...]
    base_variants: dict[str, str]
    required_monotonic_relations: tuple[tuple[str, str], ...]


def load_ablation_spec(path: Path | None = None) -> AblationSpec:
    source = path or ARTIFACT_ROOT / "evaluation" / "ablations.json"
    root = load_json(source)
    require_keys(
        root,
        ("schema_version", "base_variants", "variants", "required_monotonic_relations"),
        "ablations",
    )
    variants = tuple(Variant(**row) for row in root["variants"])
    by_id = {variant.id: variant for variant in variants}
    if len(by_id) != len(variants):
        raise ConfigurationError("ablation variant IDs must be unique")
    for variant in variants:
        if variant.backend not in {"gpu", "asic"}:
            raise ConfigurationError(f"unsupported backend in {variant.id}: {variant.backend}")
    backends = {variant.backend for variant in variants}
    base_variants = dict(root["base_variants"])
    if set(base_variants) != backends:
        raise ConfigurationError("base_variants must define a control for every configured backend")
    for backend, variant_id in base_variants.items():
        if variant_id not in by_id or by_id[variant_id].backend != backend:
            raise ConfigurationError(f"invalid {backend} base variant: {variant_id}")
        if by_id[variant_id].feature_count:
            raise ConfigurationError(f"base variant {variant_id} enables a BitGS technique")
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in root["required_monotonic_relations"]):
        raise ConfigurationError("each monotonic relation must contain stronger and weaker IDs")
    relations = tuple(
        (str(pair[0]), str(pair[1])) for pair in root["required_monotonic_relations"]
    )
    for stronger_id, weaker_id in relations:
        if stronger_id not in by_id or weaker_id not in by_id:
            raise ConfigurationError("monotonic relation names an unknown variant")
        stronger = by_id[stronger_id]
        weaker = by_id[weaker_id]
        if stronger.backend != weaker.backend:
            raise ConfigurationError("monotonic variants must use the same backend")
        if weaker.dynamic_loading and not stronger.dynamic_loading:
            raise ConfigurationError(f"{stronger_id} does not contain {weaker_id}")
        if weaker.bit_rendering and not stronger.bit_rendering:
            raise ConfigurationError(f"{stronger_id} does not contain {weaker_id}")
    return AblationSpec(
        variants=variants,
        base_variants=base_variants,
        required_monotonic_relations=relations,
    )


def load_variants(path: Path | None = None) -> tuple[Variant, ...]:
    return load_ablation_spec(path).variants

