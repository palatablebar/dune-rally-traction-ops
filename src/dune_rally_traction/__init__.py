"""Desert off-road rally tire-pressure and recovery-board micro-batch ranking engine."""

from dune_rally_traction.pipeline import DuneRallyPipeline, load_runtime_config

__version__ = "0.1.0"

__all__ = [
    "DuneRallyPipeline",
    "__version__",
    "load_runtime_config",
]
