"""
Switches for the fast path (PACS-AIG fork).

Everything behind these switches changes how fast a result is produced, never the result itself:
the in-process inference, the threaded resampling, the predictor cache and the crop cache are all
written to return exactly what the upstream code path returns (see tests/test_fast_path.py, which
runs both paths and compares them voxel by voxel).

Environment variables, read at call time (so a test or a deployment can flip them per run):

  TOTALSEG_FAST=0                    turn every fast path off: run exactly the upstream code path
  TOTALSEG_FAST_INFERENCE=0|1        in-process nnU-Net inference: no worker processes, no temp
                                     NIfTI files, argmax on the inference device
  TOTALSEG_FAST_RESAMPLE=0|1         multi-threaded resampling, bit-identical to scipy.ndimage.zoom
  TOTALSEG_PREDICTOR_CACHE=0|1       keep loaded networks in memory between calls of one process
  TOTALSEG_CROP_CACHE=0|1            reuse the rough crop segmentation when the same image is
                                     segmented again (another task on the same series)

  TOTALSEG_RESAMPLE_THREADS=N|auto   threads for resampling. Default: the caller's nr_thr_resamp
                                     when it is above 1, else auto (the usable cores, at most 8).
                                     Set 1 to force a single thread.
  TOTALSEG_PREDICTOR_CACHE_SIZE=N    networks kept in memory, least recently used first out. Default 12:
                                     a protocol that cycles through more models than this reuses none
                                     of them (total + trunk_cavities + kidney_cysts + liver_lesions is
                                     nine models), and each costs about 0.25 GB of RAM
  TOTALSEG_CROP_CACHE_SIZE=N         rough segmentations kept in memory (default 2)
  TOTALSEG_TIMING_LOG=path           append one JSON line of stage timings per model run; works for
                                     in-memory calls too, which write no timing.json
"""

import json
import os
import threading

_FALSE = ("0", "false", "no", "off", "")
_AUTO_THREAD_CAP = 8
_log_lock = threading.Lock()


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in _FALSE


def fast_enabled() -> bool:
    """The master switch. Off: every feature below is off, whatever its own variable says."""
    return _flag("TOTALSEG_FAST", True)


def _feature(name: str) -> bool:
    return fast_enabled() and _flag(name, True)


def fast_inference_enabled() -> bool:
    return _feature("TOTALSEG_FAST_INFERENCE")


def fast_resample_enabled() -> bool:
    return _feature("TOTALSEG_FAST_RESAMPLE")


def predictor_cache_enabled() -> bool:
    return _feature("TOTALSEG_PREDICTOR_CACHE")


def crop_cache_enabled() -> bool:
    return _feature("TOTALSEG_CROP_CACHE")


def usable_cpus() -> int:
    """Cores this process may run on (its affinity mask where the platform has one)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def resample_threads(nr_cpus=1) -> int:
    """Threads for one resampling call (see the module docstring)."""
    value = os.environ.get("TOTALSEG_RESAMPLE_THREADS", "").strip().lower()
    if value and value != "auto":
        try:
            return max(1, int(value))
        except ValueError:
            pass
    elif not value:
        try:
            nr_cpus = int(nr_cpus)
        except (TypeError, ValueError):
            nr_cpus = 1
        if nr_cpus > 1:
            return nr_cpus
        if nr_cpus == -1:           # the upstream convention for "all cores"
            return usable_cpus()
    return min(usable_cpus(), _AUTO_THREAD_CAP)


def predictor_cache_size() -> int:
    return _int_env("TOTALSEG_PREDICTOR_CACHE_SIZE", 12, minimum=0)


def crop_cache_size() -> int:
    return _int_env("TOTALSEG_CROP_CACHE_SIZE", 2, minimum=0)


def log_timing(record: dict) -> None:
    """Append one JSON line to TOTALSEG_TIMING_LOG, if set. Never fails a run."""
    path = os.environ.get("TOTALSEG_TIMING_LOG")
    if not path:
        return
    try:
        line = json.dumps(record, default=str)
        with _log_lock, open(path, "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass
