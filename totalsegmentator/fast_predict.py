"""
In-process nnU-Net inference for nnUNet_predict_image, and the two caches around it (PACS-AIG fork).

The upstream path, per model: write the resampled image to a temp NIfTI (gzip), let nnU-Net spawn
a preprocessing process that reads it back, predict, move the full logits to the CPU, pickle them
to a spawned export process for the argmax, write the label map to a temp NIfTI and read that
back. On a small volume that is around ten seconds of overhead per model; on a large one it is
most of the run, and none of it is GPU work.

predict_stage() returns the same low resolution label image without leaving the process:
- the network is loaded once per process and kept (the predictor cache);
- the image array goes to nnU-Net's own preprocessor (run_case_npy) with the properties the
  model's own reader returns for the image TotalSegmentator would have saved. Those come from a
  2 x 3 x 4 probe saved with the same affine and header and read by that reader, so nothing about
  the header round trip (float32 fields, reorientation) is assumed; the probe also shows the axis
  order the reader returns, and a reader that flips an axis for this affine is not taken here;
- the sliding window is nnU-Net's own;
- when nnU-Net's export would not resample the logits (TotalSegmentator resampled the image to
  the model's spacing beforehand) the argmax, which is all that export then does, runs on the
  inference device and only the label map crosses to the CPU; otherwise nnU-Net's own export
  function runs here, in process;
- the result is the image nibabel would load from the file the model's own writer would have
  written: its array order, affine and header come from a second probe written by that writer.

FastPathUnsupported is raised before any inference when a model or an input is not one this
module reproduces; the caller then runs the upstream path. Anything raised later (out of memory
included) is the model's own failure and is not retried here.

crop_cache_*: the rough segmentation TotalSegmentator runs to crop an image (task 298 at 6 mm, or
297 at 3 mm) depends only on the image, yet upstream runs it again for every task that crops.
The cache keeps it under a digest of the image's voxels, affine and crop settings.
"""

import copy
import hashlib
import inspect
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from os.path import join
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

from totalsegmentator import fast_config
from totalsegmentator.libs import nostdout

KNOWN_READERS = ("NibabelIOWithReorient", "NibabelIO", "SimpleITKIO")
CHECKPOINT = "checkpoint_final.pth"          # the checkpoint nnUNetv2_predict loads
_PROBE_SHAPE = (2, 3, 4)                     # three different lengths, so an axis order is unambiguous


_OutOfMemory = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


class FastPathUnsupported(Exception):
    """This model or input is not one the in-process path reproduces; run the upstream path."""


# --------------------------------------------------------------------------------------------------
# predictor cache
# --------------------------------------------------------------------------------------------------

class _Entry:
    def __init__(self, predictor):
        self.predictor = predictor
        self.lock = threading.Lock()      # one prediction at a time per network


_predictors = OrderedDict()
_predictors_lock = threading.Lock()


def _model_signature(model_folder, folds, checkpoint_name):
    """The files a predictor is built from, with size and mtime: a replaced checkpoint is a new key."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    use_folds = folds
    if use_folds is None:
        use_folds = nnUNetPredictor.auto_detect_available_folds(model_folder, checkpoint_name)
    if isinstance(use_folds, (str, int)):
        use_folds = [use_folds]
    files = [join(model_folder, "dataset.json"), join(model_folder, "plans.json")]
    files += [join(model_folder, f"fold_{f}", checkpoint_name) for f in use_folds]
    signature = []
    for f in files:
        stat = os.stat(f)
        signature.append((f, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


def _new_predictor(model_folder, folds, checkpoint_name, device, step_size, tta, quiet):
    """The predictor nnUNetv2_predict builds (totalsegmentator.nnunet), loaded from the model folder."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    kwargs = dict(tile_step_size=step_size, use_gaussian=True, use_mirroring=tta, device=device,
                  verbose=False, verbose_preprocessing=False, allow_tqdm=not quiet)
    if "perform_everything_on_gpu" in inspect.signature(nnUNetPredictor).parameters:   # nnunetv2 <= 2.2.1
        kwargs["perform_everything_on_gpu"] = True
    else:
        kwargs["perform_everything_on_device"] = True
    predictor = nnUNetPredictor(**kwargs)
    predictor.initialize_from_trained_model_folder(model_folder, use_folds=folds, checkpoint_name=checkpoint_name)
    return predictor


def _acquire(model_folder, folds, checkpoint_name, device, step_size, tta, quiet):
    """(cache key or None, entry) for this model on this device, set up for this call."""
    size = fast_config.predictor_cache_size()
    use_cache = fast_config.predictor_cache_enabled() and size > 0
    key, entry = None, None
    if use_cache:
        key = (os.path.realpath(model_folder), str(device),
               _model_signature(model_folder, folds, checkpoint_name))
        with _predictors_lock:
            entry = _predictors.get(key)
            if entry is not None:
                _predictors.move_to_end(key)
    if entry is None:
        entry = _Entry(_new_predictor(model_folder, folds, checkpoint_name, device, step_size, tta, quiet))
        if use_cache:
            with _predictors_lock:
                entry = _predictors.setdefault(key, entry)
                _predictors.move_to_end(key)
                while len(_predictors) > size:
                    _predictors.popitem(last=False)
    elif device.type == "cuda":
        torch.backends.cudnn.benchmark = True     # what building a predictor sets on every upstream call
    predictor = entry.predictor
    predictor.tile_step_size = step_size
    predictor.use_mirroring = tta
    predictor.allow_tqdm = not quiet
    return key, entry


def _evict(key):
    if key is not None:
        with _predictors_lock:
            _predictors.pop(key, None)


def clear_caches():
    """Drop every cached network and rough segmentation (a long-lived worker may call this)."""
    with _predictors_lock:
        _predictors.clear()
    with _crop_lock:
        _crops.clear()


# --------------------------------------------------------------------------------------------------
# what the model's own reader and writer do with the image upstream would save
# --------------------------------------------------------------------------------------------------

class _Layout:
    """How the model's reader/writer treat an image with this affine and header."""

    def __init__(self, read_perm, properties, write_perm, affine, header):
        self.read_perm = read_perm        # saved (x, y, z) array -> the array the reader returns
        self.properties = properties      # the reader's properties for the saved image
        self.write_perm = write_perm      # the array the export returns -> the written file's (x, y, z)
        self.affine = affine              # of the written label file, as nibabel loads it
        self.header = header


def _reader_name(model_folder):
    from batchgenerators.utilities.file_and_folder_operations import load_json
    return load_json(join(model_folder, "plans.json")).get("image_reader_writer")


def _check_saveable(image):
    """The array upstream's nib.save would write for this image, unchanged, or FastPathUnsupported."""
    array = np.asanyarray(image.dataobj)
    if array.ndim != 3:
        raise FastPathUnsupported(f"the image has {array.ndim} dimensions")
    if array.dtype != image.get_data_dtype() or array.dtype.kind not in "iuf":
        raise FastPathUnsupported("the header's data type is not the array's: saving would convert it")
    slope, inter = image.header.get_slope_inter()
    if (slope is not None and slope != 1) or (inter is not None and inter != 0):
        raise FastPathUnsupported("the header carries a scale or an offset")
    return array


def probe_layout(reader_name, image, tmp_dir):
    """The _Layout of the model's reader/writer for an image upstream would nib.save (see the module
    docstring). Two files of 24 voxels; raises FastPathUnsupported for anything but a plain axis
    reordering, which is all a reader does to an image TotalSegmentator has made canonical."""
    if reader_name not in KNOWN_READERS:
        raise FastPathUnsupported(f"reader {reader_name}")
    from nnunetv2.imageio.reader_writer_registry import recursive_find_reader_writer_by_name
    array = _check_saveable(image)
    rw = recursive_find_reader_writer_by_name(reader_name)()
    token = f"{os.getpid()}_{threading.get_ident()}"

    tiny = np.arange(int(np.prod(_PROBE_SHAPE))).reshape(_PROBE_SHAPE).astype(array.dtype)
    path_in = str(Path(tmp_dir) / f"fastprobe_{token}_0000.nii.gz")
    try:
        nib.save(nib.Nifti1Image(tiny, image.affine, image.header), path_in)
        read, properties = rw.read_images([path_in])
    except Exception as err:      # e.g. ITK refuses a sheared affine: upstream raises it from its own read
        raise FastPathUnsupported(f"reader {reader_name} failed on the probe: {err}") from None
    finally:
        if os.path.exists(path_in):
            os.remove(path_in)
    if read.ndim != 4 or read.shape[0] != 1 or sorted(read.shape[1:]) != sorted(_PROBE_SHAPE):
        raise FastPathUnsupported(f"reader {reader_name} returned shape {read.shape}")
    read_perm = tuple(_PROBE_SHAPE.index(s) for s in read.shape[1:])
    if not np.array_equal(read[0], tiny.transpose(read_perm).astype(np.float32)):
        raise FastPathUnsupported(f"reader {reader_name} flips an axis for this affine")

    seg = np.arange(read[0].size, dtype=np.uint8).reshape(read.shape[1:])
    path_out = str(Path(tmp_dir) / f"fastprobe_{token}_seg.nii.gz")
    try:
        rw.write_seg(seg.copy(), path_out, copy.deepcopy(properties))
        written = nib.load(path_out)
        written_array = np.asanyarray(written.dataobj)
        affine, header = np.array(written.affine, copy=True), written.header.copy()
        del written
    except Exception as err:
        raise FastPathUnsupported(f"writer {reader_name} failed on the probe: {err}") from None
    finally:
        if os.path.exists(path_out):
            os.remove(path_out)
    if sorted(written_array.shape) != sorted(seg.shape):
        raise FastPathUnsupported(f"writer {reader_name} wrote shape {written_array.shape}")
    write_perm = tuple(seg.shape.index(s) for s in written_array.shape)
    if not np.array_equal(written_array, seg.transpose(write_perm)):
        raise FastPathUnsupported(f"writer {reader_name} flips an axis for this affine")
    return _Layout(read_perm, properties, write_perm, affine, header)


def as_written(layout, array):
    """The image nibabel loads from the label file the model's writer would have written."""
    header = layout.header.copy()
    header.set_data_dtype(array.dtype)
    return nib.Nifti1Image(array, layout.affine, header)


def as_nibabel_saved(array, affine):
    """The image nibabel loads back after nib.save(nib.Nifti1Image(array, affine), <file>): the same
    voxels, with the affine and header as the NIfTI fields hold them."""
    tiny = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=array.dtype), affine)
    loaded = nib.Nifti1Image.from_bytes(tiny.to_bytes())
    return nib.Nifti1Image(array, loaded.affine, loaded.header.copy())


# --------------------------------------------------------------------------------------------------
# one model, one image
# --------------------------------------------------------------------------------------------------

def _resolve_device(device):
    """nnUNetv2_predict's device handling (totalsegmentator.nnunet), thread counts included."""
    assert device in ["cpu", "cuda", "mps"] or isinstance(device, torch.device), \
        f"-device must be either cpu, mps or cuda. Other devices are not tested/supported. Got: {device}."
    if device == "cpu":
        import multiprocessing
        torch.set_num_threads(multiprocessing.cpu_count())
        return torch.device("cpu")
    if device == "cuda":
        torch.set_num_threads(1)
        return torch.device("cuda")
    if isinstance(device, torch.device):
        torch.set_num_threads(1)
        return device
    return torch.device("mps")


def _predict_logits(predictor, data):
    """nnUNetPredictor.predict_logits_from_preprocessed_data, except that one network on a GPU leaves
    its logits where the sliding window put them (upstream moves them to the CPU at once)."""
    if len(predictor.list_of_parameters) != 1 or predictor.device.type != "cuda":
        return predictor.predict_logits_from_preprocessed_data(data)
    from nnunetv2.configuration import default_num_processes
    n_threads = torch.get_num_threads()
    torch.set_num_threads(default_num_processes if default_num_processes < n_threads else n_threads)
    try:
        network = predictor.network
        (network._orig_mod if hasattr(network, "_orig_mod") else network).load_state_dict(
            predictor.list_of_parameters[0])
        return predictor.predict_sliding_window_return_logits(data)
    finally:
        torch.set_num_threads(n_threads)


def _supports(func, keyword):
    return keyword in inspect.signature(func).parameters


_ARGMAX_ELEMENTS = 2 ** 28      # logits per argmax call on the device


def _argmax_on_device(logits):
    """torch.argmax(logits, dim=0) as a numpy array, taken slab by slab along the first spatial axis.
    Each voxel's argmax is its own, so the slabs give the indices one call would; they keep the int64
    result of a call small (a whole-body volume's would be gigabytes of GPU memory on top of the
    logits) and every call far below 2**31 elements."""
    small = logits.shape[0] <= 256
    out = np.empty(tuple(logits.shape[1:]), dtype=np.uint8 if small else np.int32)
    per_slab = max(1, _ARGMAX_ELEMENTS // max(1, int(logits[:, :1].numel())))
    for start in range(0, logits.shape[1], per_slab):
        indices = torch.argmax(logits[:, start:start + per_slab], dim=0)
        out[start:start + per_slab] = indices.to(torch.uint8 if small else torch.int32).cpu().numpy()
        del indices
    return out


def _logits_to_segmentation(predictor, logits, properties, use_cropped_logits_resampling):
    """nnU-Net's convert_predicted_logits_to_segmentation_with_correct_shape for these logits."""
    import nnunetv2.inference.export_prediction as export_module
    from nnunetv2.configuration import default_num_processes
    plans_manager, configuration_manager = predictor.plans_manager, predictor.configuration_manager
    label_manager = predictor.label_manager
    target_shape = tuple(int(i) for i in properties["shape_after_cropping_and_before_resampling"])

    same_grid = (tuple(int(i) for i in logits.shape[1:]) == target_shape
                 and configuration_manager.configuration.get("resampling_fn_probabilities")
                 == "resample_data_or_seg_to_shape")
    if same_grid and not label_manager.has_regions:
        # The export resamples nothing on an unchanged grid and then takes the argmax of the logits
        # (label_handling.convert_logits_to_segmentation). Take it where the logits are.
        segmentation = None
        if logits.device.type != "cpu":
            try:
                segmentation = _argmax_on_device(logits)
            except _OutOfMemory:
                segmentation = None
                logits = logits.to("cpu")
        if segmentation is None:
            segmentation = logits.numpy().argmax(0)          # exactly upstream's call
        del logits
        from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
        reverted = np.zeros(properties["shape_before_cropping"],
                            dtype=np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16)
        reverted = insert_crop_into_image(reverted, segmentation, properties["bbox_used_for_cropping"])
        return reverted.transpose(plans_manager.transpose_backward)

    convert = export_module.convert_predicted_logits_to_segmentation_with_correct_shape
    kwargs = {}
    if use_cropped_logits_resampling and _supports(convert, "use_cropped_logits_resampling"):
        kwargs["use_cropped_logits_resampling"] = True
    return convert(logits.cpu().detach().numpy(), plans_manager, configuration_manager, label_manager,
                   properties, return_probabilities=False, num_threads_torch=default_num_processes, **kwargs)


def stack_as_read(channels, layout):
    """The array the model's reader returns for an image's channel files (saved (x, y, z) arrays):
    reordered and stacked as float32. Read-only, since it is handed to every model of a multi-model
    task; nnU-Net's preprocessor copies it before touching it."""
    data = np.vstack([np.asanyarray(c).transpose(layout.read_perm)[None] for c in channels],
                     dtype=np.float32, casting="unsafe")
    data.setflags(write=False)
    return data


def _predict_one(predictor, data, layout, use_cropped_logits_resampling, record):
    """One image (as stack_as_read returns it) through one model: the label array of the file the
    model's writer would have written, in that file's (x, y, z) order."""
    t0 = time.time()
    properties = copy.deepcopy(layout.properties)
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=predictor.verbose_preprocessing)
    result = preprocessor.run_case_npy(data, None, properties, predictor.plans_manager,
                                       predictor.configuration_manager, predictor.dataset_json)
    if len(result) == 3:
        data, _, properties = result
    else:                                    # older nnunetv2: the properties are filled in place
        data = result[0]
    data = torch.from_numpy(data).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    t1 = time.time()
    with torch.inference_mode():
        logits = _predict_logits(predictor, data)
        t2 = time.time()
        on_device = logits.device.type != "cpu"
        segmentation = _logits_to_segmentation(predictor, logits, properties, use_cropped_logits_resampling)
        del logits
    segmentation = segmentation.astype(np.uint8 if np.max(segmentation) < 255 else np.uint16, copy=False)
    segmentation = np.ascontiguousarray(segmentation.transpose(layout.write_perm))
    t3 = time.time()
    record["preprocess"] = round(record.get("preprocess", 0.0) + t1 - t0, 3)
    record["inference"] = round(record.get("inference", 0.0) + t2 - t1, 3)
    record["export"] = round(record.get("export", 0.0) + t3 - t2, 3)
    record["logits_on_device"] = on_device
    return segmentation


def predict_cases(model_folder, folds, device, step_size, tta, quiet, cases, layout,
                  use_cropped_logits_resampling=False, record=None):
    """Each case (an array from stack_as_read) through the model in model_folder; the label arrays."""
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    from nnunetv2.utilities.helpers import empty_cache
    record = {} if record is None else record
    t0 = time.time()
    key, entry = _acquire(model_folder, folds, CHECKPOINT, device, step_size, tta, quiet)
    predictor = entry.predictor
    if predictor.configuration_manager.previous_stage_name is not None:
        raise FastPathUnsupported("a cascaded configuration")
    record["load"] = round(time.time() - t0, 3)
    with entry.lock:
        try:
            return [_predict_one(predictor, data, layout, use_cropped_logits_resampling, record)
                    for data in cases]
        except BaseException:
            _evict(key)                      # never reuse a network a failed run left in an unknown state
            raise
        finally:
            # what predict_from_data_iterator does when it is done; and the network leaves the
            # device, as upstream's does when its predictor goes out of scope
            compute_gaussian.cache_clear()
            try:
                predictor.network.to("cpu")
            except Exception:
                _evict(key)
            empty_cache(predictor.device)


# --------------------------------------------------------------------------------------------------
# the whole predict stage of nnUNet_predict_image
# --------------------------------------------------------------------------------------------------

def predict_stage(*, img_in_rsp, cascade, task_id, multimodel, do_triple_split, model, folds, trainer,
                  tta, plans, device, quiet, verbose, step_size, use_cropped_logits_resampling,
                  tmp_dir, class_map_parts=None, map_taskid_to_partname=None, class_map_inv=None,
                  timing=None):
    """What nnUNet_predict_image does between "the resampled image is ready" and "the low resolution
    label image is loaded", without the temp files and worker processes: the image upstream gets
    from nib.load(tmp_dir / "s01.nii.gz"). Raises FastPathUnsupported before any inference."""
    from nnunetv2.utilities.file_path_utilities import get_output_folder
    task_ids = list(task_id) if multimodel else [task_id]
    folders = [get_output_folder(tid, trainer, plans, model) for tid in task_ids]
    readers = {_reader_name(folder) for folder in folders}
    if len(readers) != 1:
        raise FastPathUnsupported(f"the models use different readers: {sorted(map(str, readers))}")
    reader_name = readers.pop()

    # the images upstream saves as <part>_0000.nii.gz (and _0001 for a second channel)
    if do_triple_split:
        if not quiet: print("Splitting into subparts...")
        third = img_in_rsp.shape[2] // 3
        margin = 20
        whole = img_in_rsp.get_fdata()
        parts = {"s01": [nib.Nifti1Image(whole[:, :, :third + margin], img_in_rsp.affine)],
                 "s02": [nib.Nifti1Image(whole[:, :, third + 1 - margin:third * 2 + margin], img_in_rsp.affine)],
                 "s03": [nib.Nifti1Image(whole[:, :, third * 2 + 1 - margin:], img_in_rsp.affine)]}
    else:
        parts = {"s01": [img_in_rsp] + ([cascade] if cascade else [])}
    arrays = {name: [_check_saveable(image) for image in images] for name, images in parts.items()}
    for channels in arrays.values():
        if len({c.shape for c in channels}) != 1:
            raise FastPathUnsupported("the channels differ in shape")
    with nostdout(verbose):
        layout = probe_layout(reader_name, parts["s01"][0], tmp_dir)

    device = _resolve_device(device)
    names = list(parts)
    stacked = [stack_as_read(arrays[name], layout) for name in names]
    records = []

    def run(tid, folder):
        record = {"task_id": tid}
        records.append(record)
        with nostdout(verbose):
            segs = predict_cases(folder, folds, device, step_size, tta, quiet, stacked, layout,
                                 use_cropped_logits_resampling, record)
        return dict(zip(names, segs))

    try:
        if multimodel:
            seg_combined = {name: np.zeros(arrays[name][0].shape, dtype=np.uint8) for name in names}
            for idx, (tid, folder) in enumerate(zip(task_ids, folders)):
                if not quiet: print(f"Predicting part {idx+1} of {len(task_ids)} ...")
                segs = run(tid, folder)
                # the part model's labels -> the task's labels, as upstream maps them
                part_map = class_map_parts[map_taskid_to_partname[tid]]
                lut = np.zeros(max(part_map.keys()) + 1, dtype=np.uint8)
                for jdx, class_name in part_map.items():
                    lut[jdx] = class_map_inv[class_name]
                for name in names:
                    seg = segs[name].astype(np.uint8)
                    if seg.size > 0 and seg.max() >= len(lut):
                        lut = np.pad(lut, (0, int(seg.max()) + 1 - len(lut)), mode="constant")
                    mapped_seg = lut[seg]
                    np.copyto(seg_combined[name], mapped_seg, where=mapped_seg != 0)
            images = {name: as_nibabel_saved(seg_combined[name], img_in_rsp.affine) for name in names}
        else:
            if not quiet: print("Predicting...")
            segs = run(task_ids[0], folders[0])
            images = {name: as_written(layout, segs[name]) for name in names}
    finally:
        if timing is not None:
            timing["models"] = records

    if not do_triple_split:
        return images["s01"]
    combined_img = np.zeros(img_in_rsp.shape, dtype=np.uint8)
    combined_img[:, :, :third] = np.asanyarray(images["s01"].dataobj)[:, :, :-margin]
    combined_img[:, :, third:third * 2] = np.asanyarray(images["s02"].dataobj)[:, :, margin - 1:-margin]
    combined_img[:, :, third * 2:] = np.asanyarray(images["s03"].dataobj)[:, :, margin - 1:]
    return as_nibabel_saved(combined_img, img_in_rsp.affine)


# --------------------------------------------------------------------------------------------------
# crop cache
# --------------------------------------------------------------------------------------------------

_crops = OrderedDict()
_crop_lock = threading.Lock()
_HASH_CHUNK = 64 * 1024 * 1024


def _digest_array(array):
    """A digest of an array's shape, type and values, whatever its memory layout: slabs along the
    first axis are hashed in C order on threads (hashlib frees the GIL), so the same image read from
    a file (Fortran order) and built in memory (C order) has one digest."""
    array = np.asanyarray(array)
    top = hashlib.blake2b(f"{array.shape}|{array.dtype.str}|".encode(), digest_size=20)
    if array.ndim == 0 or array.size == 0:
        top.update(array.tobytes())
        return top.hexdigest()
    per_slab = max(1, int(_HASH_CHUNK // max(1, array[0].nbytes)))
    bounds = [(i, min(i + per_slab, array.shape[0])) for i in range(0, array.shape[0], per_slab)]

    def one(bound):
        return hashlib.blake2b(np.ascontiguousarray(array[bound[0]:bound[1]]), digest_size=20).digest()

    if len(bounds) > 1:
        with ThreadPoolExecutor(max_workers=min(len(bounds), fast_config.resample_threads(1))) as pool:
            digests = list(pool.map(one, bounds))
    else:
        digests = [one(b) for b in bounds]
    for d in digests:
        top.update(d)
    return top.hexdigest()


def crop_cache_key(image_or_path, settings):
    """A key for the rough segmentation of this input under these settings, or None when the input
    is not one to key on (then nothing is cached)."""
    try:
        if isinstance(image_or_path, nib.Nifti1Image):
            header = image_or_path.header
            source = ("image", _digest_array(image_or_path.dataobj),
                      np.ascontiguousarray(image_or_path.affine, dtype="<f8").tobytes().hex(),
                      str(header.get_data_dtype()), tuple(float(z) for z in header.get_zooms()),
                      tuple(None if v is None else float(v) for v in header.get_slope_inter()))
        else:
            path = Path(image_or_path)
            if not path.is_file():
                return None                 # a DICOM folder is converted first; not keyed here
            stat = path.stat()
            source = ("file", str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except Exception:
        return None
    return (source, tuple(str(s) for s in settings))


def crop_cache_get(key):
    if key is None:
        return None
    with _crop_lock:
        image = _crops.get(key)
        if image is not None:
            _crops.move_to_end(key)
        return image


def crop_cache_put(key, image):
    size = fast_config.crop_cache_size()
    if key is None or size < 1:
        return
    with _crop_lock:
        _crops[key] = image
        _crops.move_to_end(key)
        while len(_crops) > size:
            _crops.popitem(last=False)
