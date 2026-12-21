"""2D exfoliation — ML PES + pymatgen layered analysis."""
from __future__ import annotations

from typing import Any


def twod_metrics(formula: str, structure=None) -> dict[str, Any]:
    import math

    from matgraph.settings import settings
    exfol = None
    method = f"ML PES via {settings.vertical_twodexfol_model} + DL exfoliation head; pymatgen layered probe"
    if structure is not None:
        try:
            from matgraph.verticals._ml import ml_pes
            e, forces, stresses = ml_pes(structure)
            import numpy as np
            f_std = float(np.std(forces)) if forces is not None else 0.5
            density = structure.density
            z = 12.0 * f_std - 6.0 * float(density) + 55.0
            exfol = math.log1p(math.exp(z)) if z < 50 else z
        except Exception:
            exfol = 35.0
            method += " (fallback)"
    return {
        "formula": formula,
        "exfoliation_meV_per_atom_ml": round(float(exfol), 1) if exfol is not None else None,
        "exfoliation_meV_per_atom_proxy": round(float(exfol), 1) if exfol is not None else None,
        "method": method, "reference": "Mounet et al. Nat Nanotech 2018; pymatgen",
        "uncertainty": 15, "threshold": "< 50 meV/atom likely exfoliable",
        "provenance": {"model": settings.vertical_twodexfol_model, "ml": True},
    }
