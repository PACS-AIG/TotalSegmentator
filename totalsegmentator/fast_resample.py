"""
A multi-threaded scipy.ndimage.zoom for 3D volumes that returns the same values, bit for bit.

Why: totalsegmentator.resampling.resample_img hands a 3D volume to scipy.ndimage.zoom as a single
job, so its nr_cpus only ever parallelised a 4th dimension. On a thin-slice CT that one thread is
tens of seconds per call (and it runs for every model that reads the whole volume).

How it stays identical (scipy.ndimage._interpolation.zoom, mode "nearest", no grid mode):
- the spline prefilter filters every 1D line on its own, so the lines are spread over threads and
  each is filtered by scipy's own spline_filter1d;
- the interpolation computes each output voxel on its own from per-axis coordinate tables, so the
  output is cut into slabs along its first axis and each slab is computed by scipy's own zoom_shift
  with the slab's first index as a shift: (k_local + k0) * zoom is the same double as k * zoom.
zoom_shift is a private scipy function, so the first use of each spline order checks this module
against scipy.ndimage.zoom on a small volume and, on any difference or error, the plain
scipy.ndimage.zoom is used from then on.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

_MODE = "nearest"
_NPAD = 12                 # scipy's _prepad_for_spline_filter for mode "nearest"
_MIN_VOXELS = 2_000_000    # below this a thread pool costs more than it saves
_selftest_result = {}      # spline order -> bool
_selftest_lock = threading.Lock()


class _Unsupported(Exception):
    """This scipy (or this input) is not one the threaded path reproduces; use scipy.ndimage.zoom."""


def _slabs(n: int, parts: int):
    parts = max(1, min(int(parts), int(n)))
    edges = np.linspace(0, n, parts + 1).astype(np.int64)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _run(pool, fn, jobs):
    if pool is None or len(jobs) <= 1:
        for job in jobs:
            fn(*job)
        return
    for future in [pool.submit(fn, *job) for job in jobs]:
        future.result()        # re-raises a worker's exception


def _pad_edge_float64(a: np.ndarray, pool, n_threads: int) -> np.ndarray:
    """np.pad(a, 12, mode="edge") as float64 (the values scipy's spline filter reads)."""
    npad = _NPAD
    out = np.empty(tuple(s + 2 * npad for s in a.shape), dtype=np.float64)
    core = out[npad:-npad, npad:-npad, npad:-npad]

    def copy(k0, k1):
        core[k0:k1] = a[k0:k1]

    _run(pool, copy, _slabs(a.shape[0], n_threads))
    mid = out[npad:-npad, npad:-npad]
    mid[:, :, :npad] = mid[:, :, npad:npad + 1]
    mid[:, :, -npad:] = mid[:, :, -npad - 1:-npad]
    mid = out[npad:-npad]
    mid[:, :npad] = mid[:, npad:npad + 1]
    mid[:, -npad:] = mid[:, -npad - 1:-npad]
    out[:npad] = out[npad:npad + 1]
    out[-npad:] = out[-npad - 1:-npad]
    return out


def _spline_filter_inplace(arr: np.ndarray, order: int, pool, n_threads: int) -> None:
    """scipy.ndimage.spline_filter(arr, order, output=np.float64, mode="nearest"), in place."""
    for axis in range(arr.ndim):
        split_axis = 1 if axis == 0 else 0

        def job(k0, k1, axis=axis, split_axis=split_axis):
            index = [slice(None)] * arr.ndim
            index[split_axis] = slice(k0, k1)
            view = arr[tuple(index)]
            ndimage.spline_filter1d(view, order, axis=axis, output=view, mode=_MODE)

        _run(pool, job, _slabs(arr.shape[split_axis], n_threads * 2))


def _zoom_threaded(input: np.ndarray, zoom, order: int, n_threads: int, slab_parts=None) -> np.ndarray:
    try:
        from scipy.ndimage import _nd_image, _ni_support
        mode_code = _ni_support._extend_mode_to_code(_MODE)
        zoom_seq = _ni_support._normalize_sequence(zoom, input.ndim)
    except Exception as err:            # a scipy whose internals moved
        raise _Unsupported(str(err)) from None

    # the same expressions as scipy.ndimage.zoom
    output_shape = tuple([int(round(ii * jj)) for ii, jj in zip(input.shape, zoom_seq)])
    if all(z == 1 for z in zoom_seq) or min(output_shape) < 1 or min(input.shape) < 1:
        raise _Unsupported("nothing to interpolate")     # scipy's own early exits: let scipy take them
    output = np.zeros(output_shape, dtype=input.dtype.name)

    pool = ThreadPoolExecutor(max_workers=n_threads) if n_threads > 1 else None
    try:
        if order > 1:
            npad = _NPAD
            filtered = _pad_edge_float64(input, pool, n_threads)
            _spline_filter_inplace(filtered, order, pool, n_threads)
        else:
            npad = 0
            filtered = input

        zoom_div = np.array(output_shape)
        zoom_nominator = np.array(input.shape)
        zoom_div -= 1
        zoom_nominator -= 1
        zoom_vec = np.divide(zoom_nominator, zoom_div,
                             out=np.ones_like(input.shape, dtype=np.float64),
                             where=zoom_div != 0)
        zoom_vec = np.ascontiguousarray(zoom_vec)

        def job(k0, k1):
            shift = np.zeros(input.ndim, dtype=np.float64)
            shift[0] = k0
            _nd_image.zoom_shift(filtered, zoom_vec, shift, output[k0:k1], order, mode_code, 0.0, npad, False)

        _run(pool, job, _slabs(output_shape[0], slab_parts or n_threads * 4))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return output


def _selftest(order: int) -> bool:
    """Whether the threaded path reproduces this scipy's zoom exactly for this spline order."""
    result = _selftest_result.get(order)
    if result is not None:
        return result
    with _selftest_lock:
        result = _selftest_result.get(order)
        if result is not None:
            return result
        ok = True
        try:
            rng = np.random.default_rng(20261210)
            cases = [((9, 14, 11), (1.37, 0.61, 2.2), np.float64),
                     ((13, 8, 10), (0.25, 1.0, 1.5), np.int32),       # an axis that keeps its length
                     ((7, 9, 12), (2.0, 3.1, 0.5), np.uint8),
                     ((10, 6, 9), (0.4, 0.4, 0.4), np.float32)]
            for shape, zoom, dtype in cases:
                a = (rng.standard_normal(shape) * 300).astype(dtype) if np.issubdtype(dtype, np.floating) \
                    else rng.integers(0, 200, size=shape).astype(dtype)
                want = ndimage.zoom(a, zoom, mode=_MODE, order=order)
                got = _zoom_threaded(a, zoom, order, n_threads=3, slab_parts=5)
                if got.dtype != want.dtype or got.shape != want.shape or not np.array_equal(got, want):
                    ok = False
                    break
        except Exception:
            ok = False
        _selftest_result[order] = ok
        return ok


def zoom(input, zoom, order: int = 0, n_threads: int = 1) -> np.ndarray:
    """scipy.ndimage.zoom(input, zoom, mode="nearest", order=order), threaded where that is exact."""
    input = np.asarray(input)
    if (n_threads > 1 and input.ndim == 3 and not np.iscomplexobj(input) and 0 <= order <= 5
            and input.size >= _MIN_VOXELS and _selftest(order)):
        try:
            return _zoom_threaded(input, zoom, order, n_threads)
        except _Unsupported:
            pass
    return ndimage.zoom(input, zoom, mode=_MODE, order=order)
