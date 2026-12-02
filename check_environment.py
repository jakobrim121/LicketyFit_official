"""Check the runtime for the production particle fits."""

from importlib import metadata
import json
import platform
import shutil
import sys

def main():
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 11)):
        raise SystemExit("Production fits require Linux x86-64 and Python 3.11.")
    compiler = shutil.which("g++")
    if compiler is None:
        raise SystemExit("Install g++ with C++17 and OpenMP support.")
    try:
        packages = ("numpy", "scipy", "numba", "llvmlite", "nlopt", "uproot", "awkward")
        versions = {name: metadata.version(name) for name in packages}
        from llvmlite.binding import get_host_cpu_features
        from nlopt import LN_BOBYQA, opt
    except ImportError as error:
        raise SystemExit(f"Install the runtime with python -m pip install -r requirements.txt ({error}).") from error
    features = get_host_cpu_features()
    if not (features.get("avx512f") and features.get("avx512dq")):
        raise SystemExit("The production kernels require AVX-512F and AVX-512DQ.")
    optimizer = opt(LN_BOBYQA, 2)
    print(
        json.dumps(
            dict(
                python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                compiler=compiler, packages=versions, optimizer=optimizer.get_algorithm_name()
            ), indent=2
        )
    )

if __name__ == "__main__":
    main()
