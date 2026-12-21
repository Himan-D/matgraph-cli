"""W&B-like experiment tracking for materials — local-first, wandb-compatible."""
# Drop-in: `import matgraph.tracking as wandb` or `import wandb` (if installed, syncs)
from .run import Run, current_run, init
from .store import get_run, list_runs
from .wandb_compat import _HAS_WANDB, Artifact, Image, Table, config
from .wandb_compat import finish as wandb_finish
from .wandb_compat import log as wandb_log
from .wandb_compat import log_artifact as wandb_log_artifact

# expose wandb-like top-level for `import matgraph.tracking as wandb`
log = wandb_log
log_artifact = wandb_log_artifact
finish = wandb_finish
__all__ = ["Run","init","current_run","list_runs","get_run","Artifact","Table","Image","config","log","log_artifact","finish","_HAS_WANDB"]
