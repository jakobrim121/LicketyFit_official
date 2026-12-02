"""Compile SIMD kernels once for the current CPU and compiler.

Native binaries are local cache files, never portable package assets. Their cache identity includes source, compiler,
flags, CPU features and platform. A missing compiler or unsupported CPU is recorded for the caller. Some diagnostic
components retain scalar fallbacks. The production primary and electron backends require these kernels, as does the
supplied Fir package.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sysconfig
from licketyfit import NATIVE_INITIALIZER
import threading

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def local_dependencies(source):
    """Resolve the complete quoted-include tree used by a native kernel.

    System headers belong to the compiler identity. Local physics headers and included kernels must enter the source
    hash as well.
    """
    source = Path(source).resolve()
    pending, found = [source], {source}
    while pending:
        current = pending.pop()
        for name in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"', current.read_text(), re.MULTILINE):
            included = (current.parent / name).resolve()
            if included not in found:
                if not included.is_file():
                    raise FileNotFoundError(f"{current}: missing native include {name}")
                found.add(included)
                pending.append(included)
    return sorted(found - {source})

class NativeCompiler:
    """Own one cache directory and the libraries loaded from it.

    The caller supplies the directory explicitly. No physics or detector setting is taken from environment variables.
    """
    def __init__(self, cache_directory, compiler="g++", *, fused_arithmetic=False):
        self.directory = Path(cache_directory)
        self.compiler = compiler
        self.fused_arithmetic = fused_arithmetic
        self.libraries = {}
        self.status = {}
        self.lock = threading.RLock()

    def load(self, source, *, dependencies=(), fast_math=False, openmp=False, defines=()):
        """Return a loaded library, or None with a recorded failure reason."""
        source = Path(source).resolve()
        defines = tuple(defines)
        key = (str(source), bool(fast_math), bool(openmp), defines)
        with self.lock:
            if key in self.libraries:
                return self.libraries[key]
            try:
                library, record = self._build(source, dependencies, fast_math, openmp, defines)
                self.status[source.name] = {"available": True, **record}
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                library = None
                reason = str(error)
                if isinstance(error, subprocess.CalledProcessError) and error.stderr:
                    reason += "\n" + error.stderr[-4000:]
                self.status[source.name] = {"available": False, "reason": reason}
            self.libraries[key] = library
            return library

    def function(
        self, filename, signature, *, symbol=None, dependencies=(), fast_math=False, required=True, result=ctypes.c_int
    ):
        """Bind one typed native entry point using the shared build/cache path.

        Signatures stay next to each kernel's Python array interface. Header dependencies participate in the same cache
        identity as the source.
        """
        directory = Path(__file__).parent
        source = directory / filename
        library = self.load(source, dependencies=[directory / name for name in dependencies], fast_math=fast_math)
        if library is None:
            if required:
                raise RuntimeError(f"Native kernel unavailable: {filename}: {self.status[filename]}")
            return None
        function = getattr(library, symbol or Path(filename).stem)
        function.argtypes, function.restype = signature, result
        return function

    def _build(self, source, dependencies, fast_math, openmp, defines):
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise RuntimeError("The SIMD kernels require Linux x86_64")
        import llvmlite.binding as llvm

        features = llvm.get_host_cpu_features()
        if not all(features.get(name, False) for name in ("avx512f", "avx512dq")):
            raise RuntimeError("AVX512F and AVX512DQ are unavailable")
        compiler = shutil.which(self.compiler)
        if compiler is None:
            raise RuntimeError("C++ compiler unavailable")
        version = subprocess.run([compiler, "--version"], check=True, capture_output=True, text=True, timeout=15).stdout
        flags = ["-O3", "-shared", "-fPIC", "-march=native"]
        contraction = ("fast" if self.fused_arithmetic and source.name != "charge.cpp" else "off")
        flags.append("-ffast-math" if fast_math else "-ffp-contract=" + contraction)
        if self.fused_arithmetic:
            flags.append("-fno-math-errno")
            if source.name == "count_derivative.cpp":
                flags.append("-DLF_FUSED_COUNT_DERIVATIVES")
            if source.name in {"amplitude_prepare.cpp", "count_timing.cpp"}:
                flags.append("-DLF_FAST_TIMING")
        if openmp:
            flags.append("-fopenmp")
        if NATIVE_INITIALIZER:
            # The initializer's selected branches have the original ABI and arithmetic. This flag participates in the
            # binary cache identity.
            flags.append("-DLF_INITIALIZER_NUMERICS")
        # Compile-time numerical policies share source while keeping their binaries and cache identities separate.
        flags.extend("-D" + definition for definition in defines)
        flags.append("-std=c++17")
        dependencies = sorted({Path(p).resolve() for p in dependencies} | set(local_dependencies(source)))
        identity = {
            "source_sha256": sha256(source),
            "dependencies": {
                Path(p).name: sha256(p)
                for p in dependencies
            },
            "compiler": compiler,
            "compiler_version": version,
            "flags": flags,
            "cpu": llvm.get_host_cpu_name(),
            "cpu_features": features.flatten(),
            "abi": sysconfig.get_platform(),
            "libc": platform.libc_ver()
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{source.stem}_{digest[:24]}.so"
        record_path = target.with_suffix(".json")

        # Prevent workers compiling the same library from seeing a partial file.
        import fcntl

        with target.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            valid = False
            if target.is_file() and record_path.is_file():
                try:
                    record = json.loads(record_path.read_text())
                    valid = record["identity_sha256"] == digest and record["binary_sha256"] == sha256(target)
                except (ValueError, KeyError):
                    pass
            if not valid:
                temporary = target.with_suffix(f".{os.getpid()}.tmp.so")
                try:
                    subprocess.run([compiler, *flags,
                                    str(source), "-o",
                                    str(temporary), "-lmvec", "-lm"], check=True, capture_output=True, text=True,
                                   timeout=60)
                    record = {"identity_sha256": digest, "identity": identity, "binary_sha256": sha256(temporary)}
                    temporary.replace(target)
                    temporary_record = record_path.with_suffix(f".{os.getpid()}.tmp.json")
                    temporary_record.write_text(json.dumps(record, indent=2))
                    temporary_record.replace(record_path)
                finally:
                    temporary.unlink(missing_ok=True)
        return ctypes.CDLL(str(target)), {"path": str(target), "identity_sha256": digest}
