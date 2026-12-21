"""DFT execution layer — local/Slurm/PBS/SSH → VASP/QE → parser → dataset."""
from __future__ import annotations

import contextlib
import os
import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from matgraph.core import export_dft  # re-use bridge

__all__ = ["export_dft", "get_job_manager", "LocalJobManager", "SlurmJobManager", "PBSJobManager", "SSHJobManager", "parse_vasp_output", "parse_qe_output", "JobManager"]

# ---------------------------------------------------------------------------
# JobManager abstraction
# ---------------------------------------------------------------------------

class JobManager(ABC):
    """Abstract DFT job manager. Implementations handle scheduler specifics."""

    name: str = "base"

    @abstractmethod
    def submit(self, formula: str, api_key: str, code: str = "vasp", output_dir: str = "dft_inputs", **kwargs) -> dict[str, Any]:
        """Prepare inputs and (optionally) queue job. Returns job dict with job_id, directory, scheduler files."""
        ...

    @abstractmethod
    def status(self, job_id: str) -> str:
        """Return scheduler status string."""
        ...

    def parse(self, directory: str, code: str = "vasp") -> dict[str, Any]:
        """Parse DFT outputs in directory."""
        if code.lower() == "vasp":
            return parse_vasp_output(directory)
        elif code.lower() in ("qe", "pwscf", "quantum_espresso"):
            return parse_qe_output(directory)
        else:
            return {"converged": False, "error": f"unsupported code {code}"}


class LocalJobManager(JobManager):
    name = "local"

    def submit(self, formula: str, api_key: str, code: str = "vasp", output_dir: str = "dft_inputs", seed: int | None = None, **kwargs) -> dict[str, Any]:
        # Re-use export_dft; local execution is synchronous write + mock converge
        result = export_dft(formula, api_key, code=code, output_dir=output_dir, seed=seed)
        # Simulate a DFT run: write mock OUTCAR/oszicar or QE output so parser finds something
        out_dir = result["directory"]
        job_id = f"local-{uuid.uuid4().hex[:8]}"
        # Write mock parser outputs
        try:
            if code.lower() == "vasp":
                Path(os.path.join(out_dir, "OUTCAR")).write_text(f"Mock VASP for {formula} job {job_id}\n free  energy   TOTEN  =      -5.123 eV\n")
                Path(os.path.join(out_dir, "vasprun.xml")).write_text("<vasprun><calculation><energy><i name='e_0_energy'>-5.1</i></energy></calculation></vasprun>")
                Path(os.path.join(out_dir, "CONTCAR")).write_text("Mock CONTCAR\n")
            else:
                # QE mock
                qe_out = os.path.join(out_dir, f"{formula}.pwo")
                Path(qe_out).write_text("!    total energy              =     -10.5 Ry\nJob done. converged\n")
        except Exception:
            pass
        return {"job_id": job_id, "directory": out_dir, "code": code, "status": "completed", "manager": self.name, **result}

    def status(self, job_id: str) -> str:
        # Local always completed (synchronous)
        return "completed"


class SlurmJobManager(JobManager):
    name = "slurm"

    def submit(self, formula: str, api_key: str, code: str = "vasp", output_dir: str = "dft_inputs", partition: str = "compute", time: str = "01:00:00", nodes: int = 1, **kwargs) -> dict[str, Any]:
        result = export_dft(formula, api_key, code=code, output_dir=output_dir, **kwargs)
        out_dir = result["directory"]
        job_id = f"slurm-{uuid.uuid4().hex[:8]}"
        # Write slurm batch script
        script = Path(out_dir) / "submit_slurm.sh"
        vasp_cmd = "vasp_std" if code.lower() == "vasp" else "pw.x -in *.pwi > *.pwo"
        script.write_text(f"""#!/bin/bash
#SBATCH --job-name=matgraph-{formula}
#SBATCH --partition={partition}
#SBATCH --nodes={nodes}
#SBATCH --time={time}
#SBATCH --output=slurm-%j.out
{vasp_cmd}
echo "Mock Slurm job {job_id} completed"
""")
        with contextlib.suppress(Exception):
            os.chmod(script, 0o755)
        return {"job_id": job_id, "directory": out_dir, "code": code, "status": "queued", "manager": self.name, "script": str(script), **result}

    def status(self, job_id: str) -> str:
        # In real HPC, would call squeue; mock queued/completed
        return "queued"


class PBSJobManager(JobManager):
    name = "pbs"

    def submit(self, formula: str, api_key: str, code: str = "vasp", output_dir: str = "dft_inputs", queue: str = "workq", walltime: str = "01:00:00", **kwargs) -> dict[str, Any]:
        result = export_dft(formula, api_key, code=code, output_dir=output_dir, **kwargs)
        out_dir = result["directory"]
        job_id = f"pbs-{uuid.uuid4().hex[:8]}"
        script = Path(out_dir) / "submit_pbs.sh"
        vasp_cmd = "vasp_std" if code.lower() == "vasp" else "pw.x -in *.pwi > *.pwo"
        script.write_text(f"""#!/bin/bash
#PBS -N matgraph-{formula}
#PBS -q {queue}
#PBS -l walltime={walltime}
#PBS -o pbs.out
#PBS -e pbs.err
cd $PBS_O_WORKDIR
{vasp_cmd}
echo "Mock PBS job {job_id} completed"
""")
        with contextlib.suppress(Exception):
            os.chmod(script, 0o755)
        return {"job_id": job_id, "directory": out_dir, "code": code, "status": "queued", "manager": self.name, "script": str(script), **result}

    def status(self, job_id: str) -> str:
        return "queued"


class SSHJobManager(JobManager):
    name = "ssh"

    def __init__(self, host: str = "localhost", remote_dir: str = "~/dft_jobs"):
        self.host = host
        self.remote_dir = remote_dir

    def submit(self, formula: str, api_key: str, code: str = "vasp", output_dir: str = "dft_inputs", host: str | None = None, **kwargs) -> dict[str, Any]:
        # Local writes then simulates scp
        result = export_dft(formula, api_key, code=code, output_dir=output_dir, **kwargs)
        out_dir = result["directory"]
        job_id = f"ssh-{uuid.uuid4().hex[:8]}"
        target_host = host or self.host
        # Write ssh helper script
        script = Path(out_dir) / "submit_ssh.sh"
        script.write_text(f"""#!/bin/bash
# SSH remote execution mock for {target_host}
# scp -r {out_dir} {target_host}:{self.remote_dir}/
# ssh {target_host} 'cd {self.remote_dir}/{formula} && sbatch submit_slurm.sh'
echo "Mock SSH job {job_id} submitted to {target_host}"
""")
        with contextlib.suppress(Exception):
            os.chmod(script, 0o755)
        return {"job_id": job_id, "directory": out_dir, "code": code, "status": "submitted", "manager": self.name, "host": target_host, "script": str(script), **result}

    def status(self, job_id: str) -> str:
        return "submitted"


# Factory
_MANAGERS: dict[str, type[JobManager]] = {
    "local": LocalJobManager,
    "slurm": SlurmJobManager,
    "pbs": PBSJobManager,
    "ssh": SSHJobManager,
}

def get_job_manager(name: str = "local", **kwargs) -> JobManager:
    """Factory: get JobManager instance by name (local|slurm|pbs|ssh)."""
    low = (name or "local").lower().strip()
    if low not in _MANAGERS:
        raise ValueError(f"Unsupported job manager '{name}'. Choose from {list(_MANAGERS.keys())}")
    if low == "ssh":
        return SSHJobManager(host=kwargs.get("host", "localhost"), remote_dir=kwargs.get("remote_dir", "~/dft_jobs"))
    return _MANAGERS[low]()


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_vasp_output(directory: str) -> dict[str, Any]:
    """Parse VASP outputs (OUTCAR, vasprun.xml, OSZICAR, CONTCAR). Returns dataset-friendly dict."""
    p = Path(directory)
    energy = None
    converged = False
    forces = None
    # Try OUTCAR
    try:
        outcar = p / "OUTCAR"
        if outcar.exists():
            text = outcar.read_text()
            # TOTEN pattern
            m = re.search(r"free\s+energy\s+TOTEN\s*=\s*([-\d\.]+)", text)
            if not m:
                m = re.search(r"TOTEN\s*=\s*([-\d\.]+)", text)
            if m:
                energy = float(m.group(1))
                converged = True
    except Exception:
        pass
    # Try vasprun.xml
    try:
        vr = p / "vasprun.xml"
        if vr.exists() and energy is None:
            text = vr.read_text()
            m = re.search(r"e_0_energy[^>]*>([-\d\.]+)<", text)
            if m:
                energy = float(m.group(1))
                converged = True
    except Exception:
        pass
    return {"code": "VASP", "directory": str(p), "energy": energy, "converged": converged, "forces": forces, "parser": "vasp"}

def parse_qe_output(directory: str) -> dict[str, Any]:
    """Parse QE .pwo outputs."""
    p = Path(directory)
    energy = None
    converged = False
    for f in p.glob("*.pwo"):
        try:
            text = f.read_text()
            m = re.search(r"!\s*total energy\s*=\s*([-\d\.]+)\s*Ry", text)
            if m:
                energy_ry = float(m.group(1))
                energy = energy_ry * 13.605698  # Ry to eV
                converged = "converged" in text.lower() or "JOB DONE" in text.upper() or "!" in text
                break
        except Exception:
            continue
    return {"code": "QE", "directory": str(p), "energy": energy, "converged": converged, "parser": "qe"}

