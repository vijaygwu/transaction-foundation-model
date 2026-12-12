"""
Array/DataFrame backend selection.

Uses RAPIDS (cuDF / CuPy / cuML) when they are importable (NVIDIA GPU), and
falls back to pandas / NumPy / scikit-learn otherwise (e.g. Apple Silicon).
The rest of the tokenizer package imports ``xdf`` and ``xp`` from here instead
of importing cudf / cupy directly.
"""

from contextlib import nullcontext

import numpy as np
import pandas as pd

try:  # NVIDIA path
    import cudf as xdf
    import cupy as xp

    GPU = True
except ImportError:  # CPU / Apple Silicon path
    xdf = pd
    xp = np
    GPU = False

if GPU:
    from cuml.preprocessing import KBinsDiscretizer  # noqa: F401
else:
    from sklearn.preprocessing import KBinsDiscretizer  # noqa: F401


def new_stream():
    """A non-blocking CUDA stream on GPU, otherwise None."""
    return xp.cuda.Stream(non_blocking=True) if GPU else None


def synchronize() -> None:
    if GPU:
        xp.cuda.Stream.null.synchronize()


def stream_ctx(stream):
    """``with stream_ctx(s):`` works for a CUDA stream or None."""
    return stream if stream is not None else nullcontext()


def to_host(obj):
    """cuDF object -> pandas; pandas passes through."""
    return obj.to_pandas() if hasattr(obj, "to_pandas") else obj


def to_numpy(arr):
    """CuPy array -> NumPy; NumPy passes through."""
    if isinstance(arr, (pd.Series, pd.DataFrame, pd.Index)):
        return arr.to_numpy()
    if GPU and isinstance(arr, xp.ndarray):
        return xp.asnumpy(arr)
    return np.asarray(arr)


def series_values(s):
    """Underlying values of a Series as a NumPy array."""
    if hasattr(s, "to_numpy"):
        try:
            return s.to_numpy()
        except TypeError:
            pass
    return to_numpy(s.values)


def hash_strings(s):
    """32-bit MurmurHash3 (seed 0) of each string, as uint32.

    On GPU this is ``cudf.Series.hash_values()`` (murmur3 by default). On CPU
    the same hash is computed with ``mmh3`` over the UTF-8 bytes, hashing each
    distinct value only once.
    """
    if GPU:
        return s.hash_values()
    import mmh3

    codes, uniques = pd.factorize(s, sort=False)
    hashed = np.fromiter(
        (mmh3.hash(str(u), 0, signed=False) for u in uniques),
        dtype=np.uint32,
        count=len(uniques),
    )
    return pd.Series(hashed[codes], index=s.index, dtype="uint32")
