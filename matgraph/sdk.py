import asyncio
import contextlib
from typing import Any, Optional, Union

from matgraph.config import get_api_key
from matgraph.core import (
    export_dft,
    fetch_band_structure,
    fetch_dielectric,
    fetch_elastic,
    fetch_magnetic,
    fetch_materials_data,
    fetch_phonon_dos,
    inverse_design,
    relax_structure,
    run_pipeline,
    simulate_xrd,
    stability_hull,
    substitute_material,
)
from matgraph.exceptions import ValidationError


class MatGraphSDK:
    def __init__(self, api_key: Optional[str] = None, demo: bool = False):
        self.demo = demo
        self.api_key = api_key or get_api_key()
        if not self.api_key and not self.demo:
            raise ValueError("Materials Project API key is required. Run 'matgraph setup <KEY>' or set MP_API_KEY — or use MatGraphSDK(demo=True) for bundled samples.")

    def _use_demo(self, demo: Optional[bool]) -> bool:
        return self.demo if demo is None else demo

    def predict(self, formula: str, model: str = "m3gnet", min_gap: Optional[float] = None, max_gap: Optional[float] = None, crystal_system: Optional[str] = None, seed: Optional[int] = None, as_frame: Optional[str] = None, track: bool = False, project: str = "matgraph", demo: Optional[bool] = None) -> Union[list[dict[str, Any]], Any]:
        """Predict with optional DataFrame return: as_frame='pandas'|'polars'. If track=True, logs wandb-like run. demo=True uses bundled samples (no key needed)."""
        if self._use_demo(demo):
            from matgraph.demo import demo_predict
            results = demo_predict(formula, model=model)
        else:
            results = run_pipeline(formula=formula, api_key=self.api_key or "", min_gap=min_gap, max_gap=max_gap, crystal_system=crystal_system, model=model, seed=seed)
        if track:
            try:
                from matgraph.tracking import init
                run = init(project=project, name=f"predict-{formula}", config={"formula":formula,"model":model,"seed":seed})
                for r in results:
                    run.log({"formula":r.get("formula"),"eform":r.get("predicted_form_energy"),"band_gap":r.get("true_band_gap")})
                # log table artifact
                with contextlib.suppress(Exception):
                    run.log_table("predictions", ["formula","eform","band_gap"], [[r.get("formula"),r.get("predicted_form_energy"),r.get("true_band_gap")] for r in results])
                run.finish()
            except Exception:
                pass
        if as_frame:
            return self._to_frame(results, as_frame)
        return results

    def predict_many(self, formulas: list[str], model: str = "m3gnet", crystal_system: Optional[str] = None, seed: Optional[int] = None, as_frame: Optional[str] = None, max_workers: int = 4, demo: Optional[bool] = None) -> Union[list[dict[str, Any]], Any]:
        """Batch predict — not hardcoded concurrency."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        use_demo = self._use_demo(demo)
        out = []

        def _one(f: str):
            if use_demo:
                from matgraph.demo import demo_predict
                return demo_predict(f, model=model)
            return run_pipeline(f, self.api_key or "", None, None, crystal_system, model, seed)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_one, f): f for f in formulas}
            for fut in as_completed(futs):
                try:
                    out.extend(fut.result())
                except Exception as e:
                    out.append({"formula": futs[fut], "error": str(e)})
        if as_frame:
            return self._to_frame([r for r in out if "material_id" in r], as_frame)
        return out

    async def predict_async(self, formula: str, **kw) -> Union[list[dict[str, Any]], Any]:
        return await asyncio.to_thread(self.predict, formula, **kw)

    def from_structures(self, structures: list[Any], model: str = "m3gnet", seed: Optional[int] = None) -> list[dict[str, Any]]:
        """Predict directly from pymatgen Structures — no MP fetch."""
        from matgraph.core import _provenance, _seed_everything, extract_features
        from matgraph.models import get_potential
        _seed_everything(seed)
        pot = get_potential(model)
        prov = _provenance(seed=seed)
        out = []
        for s in structures:
            feats = extract_features(s)
            energy, forces, stresses = pot.predict_pes(s)
            eform = float(pot.predict_eform(s))
            bg = pot.predict_band_gap(s)
            out.append({
                "formula": s.composition.reduced_formula,
                "features": feats,
                "m3gnet_energy": float(energy) if energy is not None else None,
                "m3gnet_forces": forces.tolist() if forces is not None else None,
                "m3gnet_stresses": stresses.tolist() if stresses is not None else None,
                "predicted_form_energy": eform,
                "predicted_band_gap": float(bg) if bg is not None else None,
                "band_gap_source": "ml_model" if bg is not None else "mp_experimental",
                "provenance": prov,
                "model_used": model.upper(),
            })
        return out

    def _to_frame(self, results: list[dict], kind: str):
        flat = [
            {
                **{k: v for k, v in r.items() if k not in ("features", "provenance", "structure", "m3gnet_forces", "m3gnet_stresses")},
                "density": r.get("features", {}).get("density"),
                "volume": r.get("features", {}).get("volume"),
            }
            for r in results
        ]
        if kind == "pandas":
            import pandas as pd
            return pd.DataFrame(flat)
        if kind == "polars":
            import polars as pl
            return pl.DataFrame(flat)
        raise ValidationError("as_frame must be 'pandas' or 'polars'")

    def evaluate(self, formula: str, model: str = "m3gnet", seed: Optional[int] = None) -> dict[str, Any]:
        # honest: only formation energy MAE, band gap MAE excluded unless model predicts it
        results = self.predict(formula, model=model, seed=seed)
        form_errors = []
        gap_errors = []
        for r in results:
            if r.get("true_band_gap") is not None and r.get("predicted_band_gap") is not None:
                gap_errors.append(abs(r["true_band_gap"] - r["predicted_band_gap"]))
            if r.get("true_form_energy") is not None and r.get("predicted_form_energy") is not None:
                form_errors.append(abs(r["true_form_energy"] - r["predicted_form_energy"]))
        return {
            "band_gap_mae": sum(gap_errors) / len(gap_errors) if gap_errors else None,
            "band_gap_mae_note": None if gap_errors else "No predicted_band_gap available — model does not predict band gap",
            "formation_energy_mae": sum(form_errors) / len(form_errors) if form_errors else None,
            "samples_evaluated": len(results),
        }

    def substitute(self, formula: str, element_out: str, element_in: str, seed: Optional[int] = None, demo: Optional[bool] = None) -> dict[str, Any]:
        if self._use_demo(demo):
            from matgraph.demo import demo_substitute
            return demo_substitute(formula, element_out, element_in)
        res: dict[str, Any] = substitute_material(formula, element_out, element_in, self.api_key or "", seed=seed)
        return res

    def xrd(self, formula: str, demo: Optional[bool] = None) -> dict[str, Any]:
        if self._use_demo(demo):
            from matgraph.demo import demo_xrd
            return demo_xrd(formula)
        docs = fetch_materials_data(formula, self.api_key or "")
        if not docs or not docs[0].structure:
            raise ValueError(f"No crystal structure found for {formula}")
        res: dict[str, Any] = simulate_xrd(docs[0].structure)
        return res

    def phonon_dos(self, formula: str, method: str = "dfpt") -> dict[str, Any]:
        res: dict[str, Any] = fetch_phonon_dos(formula, self.api_key or "", phonon_method=method)
        return res

    def design(self, min_gap: Optional[float] = None, max_gap: Optional[float] = None, crystal_system: Optional[str] = None, exclude_elements: Optional[list[str]] = None, include_elements: Optional[list[str]] = None, limit: int = 10) -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = inverse_design(api_key=self.api_key or "", min_gap=min_gap, max_gap=max_gap, crystal_system=crystal_system, exclude_elements=exclude_elements, include_elements=include_elements, limit=limit)
        return res

    def relax(self, formula: str, steps: int = 10, seed: Optional[int] = None) -> dict[str, Any]:
        res: dict[str, Any] = relax_structure(formula, self.api_key or "", steps=steps, seed=seed)
        return res

    def evolve(self, formula: str, population_size: int = 10, generations: int = 5, allowed_elements: Optional[list[str]] = None, seed: Optional[int] = None) -> list[dict[str, Any]]:
        from matgraph.ga import CrystalGA
        ga = CrystalGA(base_formula=formula, api_key=self.api_key or "", population_size=population_size, allowed_elements=allowed_elements, seed=seed)
        return ga.run(generations=generations)

    def export_dft(self, formula: str, code: str = "vasp", output_dir: str = "dft_inputs", seed: Optional[int] = None) -> dict[str, Any]:
        res: dict[str, Any] = export_dft(formula, self.api_key or "", code=code, output_dir=output_dir, seed=seed)
        return res

    def battery(self, formula: str, demo: Optional[bool] = None) -> dict[str, Any]:
        """Battery cathode screening: capacity + ML voltage estimate."""
        if self._use_demo(demo):
            from matgraph.demo import demo_battery
            return demo_battery(formula)
        from matgraph.verticals.battery import battery_metrics
        struct, fe = None, None
        try:
            docs = fetch_materials_data(formula, self.api_key or "")
            if docs:
                struct = docs[0].structure
                fe = docs[0].formation_energy_per_atom
        except Exception:
            pass
        return battery_metrics(formula, structure=struct, formation_energy_per_atom=fe)

    def stability(self, formula: str) -> list[dict[str, Any]]:
        return stability_hull(formula, self.api_key or "")

    def band_structure(self, formula: str) -> dict[str, Any]:
        return fetch_band_structure(formula, self.api_key or "")

    def elastic(self, formula: str) -> list[dict[str, Any]]:
        return fetch_elastic(formula, self.api_key or "")

    def dielectric(self, formula: str) -> list[dict[str, Any]]:
        return fetch_dielectric(formula, self.api_key or "")

    def magnetic(self, formula: str) -> list[dict[str, Any]]:
        return fetch_magnetic(formula, self.api_key or "")

    def active_learning_loop(self, formula: str, acquisition: str = "max_uncertainty", job_manager: str = "local", **kwargs) -> dict[str, Any]:
        """Phase 4 AL loop via SDK.

        Args:
            formula: base formula
            acquisition: max_uncertainty | ucb | ei | random
            job_manager: local | slurm | pbs | ssh
            **kwargs: pool_size, n_select, iterations, beta, xi, dft_code, seed, retrain, etc.
        """
        from matgraph.core import active_learning_loop as _al
        return _al(formula, self.api_key or "", acquisition=acquisition, job_manager=job_manager, **kwargs)

    # alias
    def al_loop(self, *args, **kwargs):
        return self.active_learning_loop(*args, **kwargs)
