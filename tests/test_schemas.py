import pytest
from pydantic import ValidationError

from matgraph.schemas import PredictRequest


def test_valid_formula():
    r = PredictRequest(formula="LiFePO4")
    assert r.formula == "LiFePO4"

def test_invalid_formula():
    with pytest.raises(ValidationError):
        PredictRequest(formula="not_a_formula!!!")

def test_gap_bounds_env(monkeypatch):
    # default max 10
    with pytest.raises(ValidationError):
        PredictRequest(formula="Si", min_gap=20)

def test_crystal_system_normalization():
    r = PredictRequest(formula="Si", crystal_system="cubic")
    assert r.crystal_system == "Cubic"
