"""Pydantic v2 schemas — single source of truth for validation."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

VALID_CRYSTAL_SYSTEMS = {"triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic"}

FORMULA_RE = re.compile(r"^([A-Z][a-z]?\d*)+$")

class PredictRequest(BaseModel):
    formula: str = Field(..., description="Chemical formula, e.g. LiFePO4")
    min_gap: float | None = Field(None, description="eV")
    max_gap: float | None = Field(None, description="eV")
    crystal_system: str | None = None
    model: str = Field("m3gnet", description="m3gnet | chgnet (future) | alignn (future)")
    seed: int | None = None

    @field_validator("min_gap", "max_gap")
    @classmethod
    def _gap_bounds(cls, v: float | None) -> float | None:
        if v is None:
            return v
        from matgraph.settings import settings
        if not (settings.schema_min_gap <= v <= settings.schema_max_gap):
            raise ValueError(f"gap must be in [{settings.schema_min_gap}, {settings.schema_max_gap}]")
        return v

    @field_validator("formula")
    @classmethod
    def _formula(cls, v: str) -> str:
        v = v.strip()
        if not FORMULA_RE.match(v):
            raise ValueError(f"Invalid formula syntax: {v}")
        return v

    @field_validator("crystal_system")
    @classmethod
    def _crystal(cls, v: str | None) -> str | None:
        if v is None:
            return None
        low = v.lower()
        if low not in VALID_CRYSTAL_SYSTEMS:
            raise ValueError(f"crystal_system must be one of {sorted(VALID_CRYSTAL_SYSTEMS)}")
        # Return canonical Capitalized form
        return low.capitalize()

    @field_validator("model")
    @classmethod
    def _model(cls, v: str) -> str:
        low = v.lower()
        if low not in {"m3gnet", "cgcnn", "megnet", "chgnet", "omat24", "equiformer"}:
            raise ValueError("model must be one of m3gnet|cgcnn|megnet|chgnet|omat24|equiformer")
        return low

class MaterialFeaturesSchema(BaseModel):
    num_elements: int
    mean_atomic_mass: float
    volume: float
    density: float

class ProvenanceSchema(BaseModel):
    mp_api_version: str | None = None
    matgl_version: str | None = None
    m3gnet_pes_model: str = Field(default_factory=lambda: __import__("matgraph.settings", fromlist=["settings"]).settings.pes_model)
    m3gnet_eform_model: str = Field(default_factory=lambda: __import__("matgraph.settings", fromlist=["settings"]).settings.eform_model)
    timestamp_utc: str
    git_sha: str | None = None
    device: str = "cpu"
    seed: int | None = None
    band_gap_source: str = "mp_experimental"  # or "ml_model" when real model exists

class MaterialPredictionSchema(BaseModel):
    material_id: str
    formula: str
    crystal_system: str
    true_band_gap: float | None = None
    predicted_band_gap: float | None = None  # None until real ML band-gap model ships
    band_gap_source: str = "mp_experimental"
    band_gap_note: str | None = None
    true_form_energy: float | None = None
    predicted_form_energy: float | None = None
    m3gnet_energy: float | None = None
    m3gnet_forces: list[list[float]] | None = None
    m3gnet_stresses: list[float] | None = None
    features: MaterialFeaturesSchema
    model_used: str
    provenance: ProvenanceSchema

class StabilitySchema(BaseModel):
    material_id: str
    formula: str
    formation_energy_per_atom: float | None
    energy_above_hull: float
    is_stable: bool | None
    stability_label: Literal["Stable","Metastable","Unstable"]

class SubstituteResultSchema(BaseModel):
    original: dict
    hypothetical: dict
    is_more_stable: bool
    provenance: ProvenanceSchema

# For batch
class BatchPredictRequest(BaseModel):
    formulas: list[str] = Field(..., min_length=1, max_length=50)
    model: str = "m3gnet"
    crystal_system: str | None = None
    seed: int | None = None
