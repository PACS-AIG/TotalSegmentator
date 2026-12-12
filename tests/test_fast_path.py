"""
The fast path against the upstream path, voxel for voxel (PACS-AIG fork; totalsegmentator/fast_*.py).

Every end-to-end case runs the same call twice in one process: once with TOTALSEG_FAST=0 (the
upstream code path: temp NIfTI files, nnU-Net's worker processes, single-threaded resampling) and
once with the fast path on, then requires the two results to be the same image: equal label
arrays, equal affines, equal header zooms and data type, equal label-map extension. They run on
the CPU by default, where inference is deterministic, so "equal" means every voxel. On a GPU two
runs of the upstream path may already differ at a few boundary voxels, so there
(TOTALSEG_TEST_DEVICE=gpu) each case reports how many voxels differ and fails only above 0.5% of
the labelled voxels.

The unit cases need no weights. The end-to-end cases need the weights of the tasks they run and
never download any: a case whose weights are not under TOTALSEG_WEIGHTS_PATH is skipped.

  python tests/test_fast_path.py                  # every case
  python tests/test_fast_path.py units total_fastest crop_cache
  pytest tests/test_fast_path.py
"""

import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

REFERENCE = Path(__file__).parent / "reference_files"
DEVICE = os.environ.get("TOTALSEG_TEST_DEVICE", "cpu")
EXACT = DEVICE == "cpu"


class Skip(Exception):
    pass


@contextlib.contextmanager
def environ(**values):
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def need_weights(*task_ids):
    from totalsegmentator.config import get_weights_dir
    root = get_weights_dir()
    missing = [i for i in task_ids if not list(Path(root).glob(f"Dataset{i:03d}_*"))]
    if missing:
        raise Skip(f"no weights for task ids {missing} under {root}")


def ct(name="example_ct.nii.gz", dtype=None):
    img = nib.load(REFERENCE / name)
    data = np.asanyarray(img.dataobj)
    return nib.Nifti1Image(data.astype(dtype) if dtype else data, img.affine)


def segment(image, fast_path, clear=True, **kwargs):
    from totalsegmentator import fast_predict
    from totalsegmentator.python_api import totalsegmentator
    if clear:
        fast_predict.clear_caches()
    start = time.time()
    with environ(TOTALSEG_FAST="1" if fast_path else "0"):
        try:
            out = totalsegmentator(image, None, ml=True, quiet=True, skip_saving=True, device=DEVICE,
                                   nr_thr_resamp=1, nr_thr_saving=1, **kwargs)
        except SystemExit:      # show_license_info() exits when TOTALSEG_HOME_DIR holds no licence
            raise Skip(f"{kwargs.get('task', 'total')} needs a licence that this home directory does not hold") from None
    return out, time.time() - start


def dice(a, b):
    labels = np.union1d(np.unique(a), np.unique(b))
    labels = labels[labels != 0]
    scores = [2.0 * np.sum((a == v) & (b == v)) / max(1, np.sum(a == v) + np.sum(b == v)) for v in labels]
    return float(np.min(scores)) if scores else 1.0


def same_image(fast, upstream, what, allow_empty=False):
    a, b = np.asanyarray(fast.dataobj), np.asanyarray(upstream.dataobj)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{what}: dtype {a.dtype} != {b.dtype}"
    assert allow_empty or b.any(), f"{what}: the upstream result is empty, so the comparison shows nothing"
    differing = int(np.count_nonzero(a != b))
    allowed = 0 if EXACT else int(0.005 * np.count_nonzero(b))
    assert differing <= allowed, f"{what}: {differing} of {a.size} voxels differ (lowest Dice {dice(a, b):.4f})"
    assert np.array_equal(fast.affine, upstream.affine), f"{what}: affines differ\n{fast.affine}\n{upstream.affine}"
    assert fast.header.get_zooms() == upstream.header.get_zooms(), f"{what}: header zooms differ"
    assert fast.header.get_data_dtype() == upstream.header.get_data_dtype(), f"{what}: header dtype differs"
    extensions = [[e.get_content() for e in img.header.extensions] for img in (fast, upstream)]
    assert extensions[0] == extensions[1], f"{what}: label map extensions differ"
    return int(np.count_nonzero(b)), len(np.unique(b)) - 1, differing


def compare(image, what, allow_empty=False, **kwargs):
    upstream, t_up = segment(image, fast_path=False, **kwargs)
    fast, t_fast = segment(image, fast_path=True, **kwargs)
    voxels, labels, differing = same_image(fast, upstream, what, allow_empty)
    found = f"{labels} labels, {voxels} voxels" if voxels else "nothing found by either path (a lesion task on a CT without one)"
    if not EXACT:                      # on the CPU a pass already means every voxel is equal
        found += ", identical to upstream" if differing == 0 else f", {differing} voxels differ from upstream"
    return f"{found}; upstream {t_up:.1f}s, fast {t_fast:.1f}s"


# ---------------------------------------------------------------------------------------------- units

def test_units_threaded_zoom_is_scipy_zoom():
    from scipy import ndimage
    from totalsegmentator import fast_resample
    rng = np.random.default_rng(7)
    assert all(fast_resample._selftest(order) for order in range(6)), "this scipy is not reproduced"
    for trial in range(40):
        shape = tuple(int(x) for x in rng.integers(6, 36, size=3))
        zoom = tuple(float(x) for x in rng.uniform(0.25, 2.8, size=3))
        if trial % 5 == 0:
            zoom = (zoom[0], 1.0, zoom[2])
        order = trial % 4
        dtype = [np.float64, np.float32, np.int32, np.int16, np.uint8][trial % 5]
        a = (rng.standard_normal(shape) * 400).astype(dtype) if np.issubdtype(dtype, np.floating) \
            else rng.integers(0, 250, size=shape).astype(dtype)
        want = ndimage.zoom(a, zoom, mode="nearest", order=order)
        got = fast_resample._zoom_threaded(a, zoom, order, n_threads=4, slab_parts=7)
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (shape, zoom, order, dtype)
    return "40 random volumes, spline orders 0 to 3"


def test_units_change_spacing_is_unchanged():
    from totalsegmentator.resampling import change_spacing
    rng = np.random.default_rng(11)
    affine = np.diag([0.8, 0.8, 2.5, 1.0])
    image = nib.Nifti1Image((rng.standard_normal((150, 140, 110)) * 300).astype(np.float32), affine)
    labels = nib.Nifti1Image(rng.integers(0, 118, size=(80, 75, 183)).astype(np.uint8), np.diag([1.5, 1.5, 1.5, 1.0]))
    results = {}
    for fast in (False, True):
        with environ(TOTALSEG_FAST="1" if fast else "0", TOTALSEG_RESAMPLE_THREADS="6"):
            down = change_spacing(image, [1.5, 1.5, 1.5], order=3, dtype=np.int32, nr_cpus=1)
            up = change_spacing(labels, [1.5, 1.5, 1.5], (150, 140, 110), order=0, dtype=np.uint8, nr_cpus=1,
                                force_affine=affine)
            results[fast] = (down, up)
    for fast_img, upstream_img in zip(results[True], results[False]):
        a, b = np.asanyarray(fast_img.dataobj), np.asanyarray(upstream_img.dataobj)
        assert a.dtype == b.dtype and np.array_equal(a, b)
        assert np.array_equal(fast_img.affine, upstream_img.affine)
    return "cubic down to 1.5 mm as int32, nearest back up as uint8"


def test_units_probe_reads_what_the_reader_reads():
    import tempfile
    from totalsegmentator.nnunet import nnUNetPredictor  # noqa: F401  (applies the fork's nnU-Net patches)
    from totalsegmentator import fast_predict
    from nnunetv2.imageio.reader_writer_registry import recursive_find_reader_writer_by_name
    rng = np.random.default_rng(3)
    shear = np.array([[1.4, 0.0, 0.0, -90.0], [0.0, 1.4, 0.3, 12.5], [0.0, 0.0, 2.0, 40.0], [0, 0, 0, 1.0]])
    with tempfile.TemporaryDirectory() as tmp:
        for reader in ("NibabelIOWithReorient", "SimpleITKIO"):
            for affine in (np.diag([1.5, 1.5, 1.5, 1.0]), np.diag([0.75, 0.75, 1.0, 1.0]) + np.eye(4) * 0, shear):
                data = rng.integers(-1000, 1500, size=(9, 11, 13)).astype(np.int32)
                image = nib.Nifti1Image(data, affine)
                try:
                    layout = fast_predict.probe_layout(reader, image, tmp)
                except fast_predict.FastPathUnsupported:
                    continue
                path = str(Path(tmp) / "whole_0000.nii.gz")
                nib.save(image, path)
                rw = recursive_find_reader_writer_by_name(reader)()
                want, props = rw.read_images([path])
                got = np.vstack([data.transpose(layout.read_perm)[None]], dtype=np.float32, casting="unsafe")
                assert np.array_equal(got, want), reader
                assert np.array_equal(props["spacing"], layout.properties["spacing"]), reader
                seg = rng.integers(0, 40, size=want.shape[1:]).astype(np.uint8)
                out = str(Path(tmp) / "whole.nii.gz")
                rw.write_seg(seg.copy(), out, props)
                loaded = nib.load(out)
                mine = fast_predict.as_written(layout, np.ascontiguousarray(seg.transpose(layout.write_perm)))
                assert np.array_equal(np.asanyarray(loaded.dataobj), np.asanyarray(mine.dataobj)), reader
                assert np.array_equal(loaded.affine, mine.affine), reader
                assert loaded.header.get_zooms() == mine.header.get_zooms(), reader
        flipped = nib.Nifti1Image(np.zeros((5, 6, 7), np.int32), np.diag([-1.0, -1.0, 1.0, 1.0]))   # LPS
        try:
            fast_predict.probe_layout("NibabelIOWithReorient", flipped, tmp)
            raise AssertionError("a reader that flips axes must not take the fast path")
        except fast_predict.FastPathUnsupported:
            pass
    return "array order, properties and written header match the readers' own; a flipping reader is refused"


def test_units_argmax_is_the_export():
    need_weights(298)
    import torch
    from totalsegmentator.config import setup_nnunet
    setup_nnunet()
    from totalsegmentator.nnunet import nnUNetPredictor  # noqa: F401
    from totalsegmentator import fast_predict
    import nnunetv2.inference.export_prediction as export_module
    from nnunetv2.utilities.file_path_utilities import get_output_folder
    folder = get_output_folder(298, "nnUNetTrainer_4000epochs_NoMirroring", "nnUNetPlans", "3d_fullres")
    predictor = fast_predict._new_predictor(folder, [0], fast_predict.CHECKPOINT, torch.device("cpu"), 0.5, False, True)
    heads = predictor.label_manager.num_segmentation_heads
    generator = torch.Generator().manual_seed(5)
    logits = (torch.randn((heads, 21, 34, 27), generator=generator) * 6).half()
    logits[:, 3:6] = logits[:1, 3:6]                       # ties: every class equal there
    properties = {"shape_before_cropping": (25, 34, 30), "bbox_used_for_cropping": [[2, 23], [0, 34], [1, 28]],
                  "shape_after_cropping_and_before_resampling": (21, 34, 27), "spacing": [6.0, 6.0, 6.0]}
    want = export_module.convert_predicted_logits_to_segmentation_with_correct_shape(
        logits.clone().numpy(), predictor.plans_manager, predictor.configuration_manager, predictor.label_manager,
        dict(properties), return_probabilities=False)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + \
              (["mps"] if torch.backends.mps.is_available() else [])
    checked = []
    for device in devices:
        try:
            moved = logits.clone().to(device)
        except Exception:
            continue
        whole = fast_predict._ARGMAX_ELEMENTS
        try:
            for per_call in (whole, heads * 34 * 27 * 4):        # one call, then slabs of four planes
                fast_predict._ARGMAX_ELEMENTS = per_call
                got = fast_predict._logits_to_segmentation(predictor, moved.clone(), dict(properties), False)
                assert got.dtype == want.dtype and np.array_equal(got, want), \
                    f"argmax on {device} differs from the export"
        finally:
            fast_predict._ARGMAX_ELEMENTS = whole
        checked.append(device)
    return f"same label map as nnU-Net's export, ties included, in one call and in slabs, on {', '.join(checked)}"


# ----------------------------------------------------------------------------------------- end to end

def test_total_fastest():
    need_weights(298)
    return compare(ct(), "total --fastest (6 mm, one model)", fastest=True)


def test_total_fast_unresampled():
    need_weights(297)
    return compare(ct(), "total --fast on a 3 mm image (nothing to resample)", fast=True)


def test_total_fast_split():
    need_weights(297)
    return compare(ct(), "total --fast, force_split (one model, three parts)", fast=True, force_split=True)


def test_total_roi_subset_float32():
    need_weights(298, 291, 293)
    return compare(ct(dtype=np.float32), "total roi_subset on a float32 image (rough crop, then two part models)",
                   roi_subset=["liver", "kidney_left", "aorta"])


def test_total_roi_subset_split():
    need_weights(298, 291)
    return compare(ct(), "total roi_subset, force_split (part model on three parts)",
                   roi_subset=["liver", "spleen"], force_split=True)


def test_total_full_small():
    need_weights(291, 292, 293, 294, 295)
    return compare(ct("example_ct_sm.nii.gz"), "total, all five part models")


def test_vertebrae_pp():
    need_weights(803)
    return compare(ct(), "vertebrae_pp (postprocessing reads the low resolution header)", task="vertebrae_pp")


def test_trunk_cavities():
    need_weights(343)
    return compare(ct(), "trunk_cavities", task="trunk_cavities")


def test_kidney_cysts():
    need_weights(298, 789)
    return compare(ct(), "kidney_cysts (rough crop, then one model on the crop)", allow_empty=True,
                   task="kidney_cysts")


def test_liver_lesions():
    need_weights(297, 591)
    return compare(ct(), "liver_lesions (robust crop, anisotropic target spacing)", task="liver_lesions")


def test_pleural_effusion_native_spacing():
    need_weights(298, 315)
    return compare(ct(), "pleural_pericard_effusion (nnU-Net resamples: the export runs in process)",
                   task="pleural_pericard_effusion")


def test_higher_order_resampling():
    need_weights(297)
    img = ct()
    stretched = nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine @ np.diag([0.8, 0.8, 0.9, 1.0]))
    return compare(stretched, "total --fast, higher_order_resampling (cropped logits resampling)",
                   fast=True, higher_order_resampling=True)


def test_orientations():
    need_weights(298)
    img = ct()
    notes = []
    for codes in ("LPS", "PIR", "ASL"):
        ornt = nib.orientations.axcodes2ornt(codes)
        reoriented = img.as_reoriented(nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"), ornt))
        reoriented = nib.Nifti1Image(np.ascontiguousarray(np.asanyarray(reoriented.dataobj)), reoriented.affine)
        notes.append(f"{codes}: " + compare(reoriented, f"total --fastest on a {codes} image", fastest=True))
    return "; ".join(notes)


def test_oblique_affine():
    need_weights(298)
    img = ct()
    angle = np.deg2rad(9.0)
    rotate = np.array([[1, 0, 0, 0], [0, np.cos(angle), -np.sin(angle), 0], [0, np.sin(angle), np.cos(angle), 0],
                       [0, 0, 0, 1.0]])
    shear = np.eye(4)
    shear[1, 2] = 0.12                                    # a tilted gantry: slices slide along y
    notes = []
    for name, affine in (("rotated", rotate @ img.affine), ("sheared", img.affine @ shear)):
        notes.append(f"{name}: " + compare(nib.Nifti1Image(np.asanyarray(img.dataobj), affine),
                                           f"total --fastest on a {name} affine", fastest=True))
    return "; ".join(notes)


def test_crop_cache():
    need_weights(298, 291, 315)
    from totalsegmentator import fast_predict
    image = ct()
    task = "pleural_pericard_effusion"            # crops to the lungs with the same rough model as roi_subset
    upstream, _ = segment(image, fast_path=False, task=task)
    fast_predict.clear_caches()
    segment(image, fast_path=True, clear=False, roi_subset=["liver"])           # leaves the rough segmentation
    assert len(fast_predict._crops) == 1, "the rough segmentation was not kept"
    kept = next(iter(fast_predict._crops.values()))
    # a new object with the same voxels in another memory layout (C order; the file's is Fortran order)
    again = nib.Nifti1Image(np.ascontiguousarray(np.asanyarray(image.dataobj)), image.affine)
    cached, t_cached = segment(again, fast_path=True, clear=False, task=task)
    assert len(fast_predict._crops) == 1 and next(iter(fast_predict._crops.values())) is kept, \
        "the same image did not reuse the rough segmentation"
    same_image(cached, upstream, f"{task} on a reused rough segmentation")
    other = np.asanyarray(image.dataobj).copy()
    other[5, 5, 5] += 1
    assert fast_predict.crop_cache_key(nib.Nifti1Image(other, image.affine), (1,)) != \
        fast_predict.crop_cache_key(image, (1,)), "one changed voxel must be another key"
    return f"second task reused the rough segmentation ({t_cached:.1f}s) and matches upstream"


def test_predictor_cache():
    need_weights(298)
    from totalsegmentator import fast_predict
    image = ct()
    upstream, _ = segment(image, fast_path=False, fastest=True)
    fast_predict.clear_caches()
    first, t_first = segment(image, fast_path=True, clear=False, fastest=True)
    assert len(fast_predict._predictors) == 1
    entry = next(iter(fast_predict._predictors.values()))
    second, t_second = segment(image, fast_path=True, clear=False, fastest=True)
    assert next(iter(fast_predict._predictors.values())) is entry, "the network was loaded again"
    same_image(first, upstream, "first run on a fresh network")
    same_image(second, upstream, "second run on the kept network")
    with environ(TOTALSEG_PREDICTOR_CACHE="0"):
        fast_predict.clear_caches()
        third, _ = segment(image, fast_path=True, clear=False, fastest=True)
        assert len(fast_predict._predictors) == 0
    same_image(third, upstream, "with the predictor cache off")
    return f"first {t_first:.1f}s, again on the kept network {t_second:.1f}s"


def test_statistics_unchanged():
    need_weights(298)
    import json
    image = ct()
    (upstream, stats_upstream), _ = segment(image, fast_path=False, fastest=True, statistics=True)
    (fast, stats_fast), _ = segment(image, fast_path=True, fastest=True, statistics=True)
    differing = same_image(fast, upstream, "total --fastest with statistics")[2]
    assert len(stats_upstream) > 0, "no statistics came back"
    if differing == 0:
        assert json.dumps(stats_fast, sort_keys=True) == json.dumps(stats_upstream, sort_keys=True), \
            "the statistics differ"
    return f"{len(stats_upstream)} structures, the same volumes and intensities"


def test_result_carries_no_float_copy():
    need_weights(298)
    image = ct()
    upstream, _ = segment(image, fast_path=False, fastest=True)
    fast, _ = segment(image, fast_path=True, fastest=True)
    assert fast._fdata_cache is None, "a float64 copy of the label map is cached on the returned image"
    same_image(fast, upstream, "total --fastest")
    if EXACT:
        assert np.array_equal(fast.get_fdata(), upstream.get_fdata()), "get_fdata() differs"
    kept = upstream._fdata_cache.nbytes if upstream._fdata_cache is not None else 0
    return (f"the label map is {np.asanyarray(fast.dataobj).nbytes} bytes; the upstream path also leaves "
            f"a float64 copy of {kept} bytes on the image it returns")


CASES = [test_units_threaded_zoom_is_scipy_zoom, test_units_change_spacing_is_unchanged,
         test_units_probe_reads_what_the_reader_reads, test_units_argmax_is_the_export,
         test_total_fastest, test_total_fast_unresampled, test_total_fast_split, test_total_roi_subset_float32,
         test_total_roi_subset_split, test_total_full_small, test_vertebrae_pp, test_trunk_cavities,
         test_kidney_cysts, test_liver_lesions, test_pleural_effusion_native_spacing,
         test_higher_order_resampling, test_orientations, test_oblique_affine, test_crop_cache,
         test_predictor_cache, test_statistics_unchanged, test_result_carries_no_float_copy]


def main(argv):
    wanted = [a for a in argv if not a.startswith("-")]
    cases = [c for c in CASES if not wanted or any(w in c.__name__ for w in wanted)]
    failed = 0
    for case in cases:
        name = case.__name__[len("test_"):]
        start = time.time()
        try:
            note = case()
            print(f"PASS  {name}  ({time.time() - start:.0f}s)  {note or ''}", flush=True)
        except Skip as why:
            print(f"SKIP  {name}  {why}", flush=True)
        except AssertionError as err:
            failed += 1
            print(f"FAIL  {name}  ({time.time() - start:.0f}s)  {err}", flush=True)
    print(f"{len(cases) - failed} of {len(cases)} cases without a failure on {DEVICE}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
else:
    try:                                   # under pytest a Skip is a skip
        import pytest

        def _wrap(case):
            def wrapped():
                try:
                    case()
                except Skip as why:
                    pytest.skip(str(why))
            wrapped.__name__ = case.__name__
            return wrapped

        for _case in CASES:
            globals()[_case.__name__] = _wrap(_case)
    except ImportError:
        pass
