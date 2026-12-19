import hashlib
import os
from pathlib import Path


def numba_cache_dir() -> Path:
    """A compile cache folder of its own for each state of the Numba code.

    Numba recompiles a cached function only when that function's own file changes, not when code it calls in
    another file does, so the default cache can keep running old physics.
    """
    package = Path(__file__).resolve().parent

    digest = hashlib.sha256()

    for path in sorted(package.rglob("*.py")):
        source = path.read_bytes()

        if b"njit" in source:
            digest.update(str(path.relative_to(package)).encode() + b"\0" + source + b"\0")

    return package.parents[1] / "cache" / "numba" / digest.hexdigest()[:16]


os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_cache_dir()))
