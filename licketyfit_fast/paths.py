"""Worker-stage selection and one-thread numerical execution."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "licketyfit"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "EMITTER_PHOTON_SCATTER_NATIVE_THREADS",
)

def limit_numerical_threads():
    """Assign one numerical thread to this process before importing its math libraries."""
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"

def configure(stage, cache_directory):
    """Call before importing NumPy or the shared fitting package."""
    if stage not in {"native", "increment", "wcte"}:
        raise ValueError(f"Unknown engine stage: {stage}")
    initializer = stage == "native"
    loaded = sys.modules.get("licketyfit")
    if loaded is not None and loaded.NATIVE_INITIALIZER != initializer:
        raise RuntimeError("Initialize each numerical fitting stage in its own worker process")
    limit_numerical_threads()
    cache = Path(cache_directory).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    # Shared files contain stage-specific constants compiled by Numba. Its disk cache does not track imported globals,
    # so stages need separate roots.
    variant = "initializer" if stage == "native" else "correlated"
    os.environ["NUMBA_CACHE_DIR"] = str(cache / f"numba_{variant}")
    os.environ["LICKETYFIT_NUMERICS"] = "initializer" if initializer else "correlated"
    sys.path.insert(0, str(ROOT))
    return cache
