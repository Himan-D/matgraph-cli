"""Unit tests for evals/benchmark.py and dft/__init__.py."""

from pathlib import Path

from matgraph.dft import parse_qe_output, parse_vasp_output
from matgraph.evals.benchmark import random_split_benchmark, time_split_benchmark


def test_time_split_benchmark_aligns_when_none_present():
    # First row has None; previously zip(results, pairs) misaligned material_id with pairs!
    results = [
        {"material_id": "mp-1", "true_form_energy": None, "predicted_form_energy": -1.0},
        {"material_id": "mp-2", "true_form_energy": -1.0, "predicted_form_energy": -1.0},
        {"material_id": "mp-3", "true_form_energy": -2.0, "predicted_form_energy": -2.0},
        {"material_id": "mp-4", "true_form_energy": -3.0, "predicted_form_energy": -3.0},
        {"material_id": "mp-5", "true_form_energy": -4.0, "predicted_form_energy": -4.0},
    ]
    res = time_split_benchmark(results, test_size=0.25)
    assert res["mae"] == 0.0
    assert res["n_test"] == 1


def test_random_split_benchmark_basic():
    results = [
        {"material_id": f"mp-{i}", "true_form_energy": -float(i), "predicted_form_energy": -float(i)}
        for i in range(1, 7)
    ]
    res = random_split_benchmark(results, test_size=0.34, seed=42)
    assert res["mae"] == 0.0
    assert res["n_test"] == 2


def test_dft_parsers_no_fake_energy_fallback(tmp_path: Path):
    # A file mentioning 'energy' without actual VASP/QE output must NOT return -5.0 / -10.0
    (tmp_path / "notes.txt").write_text("total energy discussion\n")
    (tmp_path / "fake.pwo").write_text("total energy not converged\n")
    vasp = parse_vasp_output(str(tmp_path))
    qe = parse_qe_output(str(tmp_path))
    assert vasp["energy"] is None
    assert vasp["converged"] is False
    assert qe["energy"] is None
    assert qe["converged"] is False


def test_dft_parsers_real_output(tmp_path: Path):
    (tmp_path / "OUTCAR").write_text(
        "free  energy   TOTEN  =       -12.3456 eV\n"
        "reached required accuracy - stopping structural energy minimisation\n"
    )
    vasp = parse_vasp_output(str(tmp_path))
    assert vasp["energy"] == -12.3456
    assert vasp["converged"] is True

    (tmp_path / "Si.pwo").write_text("!    total energy              =     -10.0000 Ry\nJOB DONE.\n")
    qe = parse_qe_output(str(tmp_path))
    assert abs(qe["energy"] - (-136.05698)) < 1e-4
    assert qe["converged"] is True
