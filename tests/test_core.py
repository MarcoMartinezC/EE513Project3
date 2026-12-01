"""Tests for the core functions: splits, loading, references, the noise model, and the scores."""

from pathlib import Path

import numpy as np
import pytest

from fmd_denoise import data, metrics
from fmd_denoise.noise import NoiseModel, binned, fit_line, gat_forward, gat_inverse, pixel_moments
from tests import synthetic


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fmd")
    cleans = synthetic.make(root, configs=("Confocal_FISH",), n_fields=20, n_frames=12, size=64)
    return root, cleans


# ---- splits and loading -----------------------------------------------------------------

def test_splits_disjoint_and_cover_all_fields():
    tr, tu, te = (set(data.fields(s)) for s in ("train", "tune", "test"))
    assert not (tr & tu or tr & te or tu & te)
    assert tr | tu | te == set(range(1, 21))


@pytest.mark.parametrize("split", ["train", "tune"])
def test_no_test_field_passes_a_train_or_tune_guard(split):
    for f in data.TEST_FIELDS:
        with pytest.raises(ValueError):
            data.require_split(f, split)


def test_excluded_field_is_a_training_field():
    assert all(f in data.TRAIN_FIELDS for _, f in data.EXCLUDE)


def test_load_stack_skips_desktop_ini(fake_root):
    root, _ = fake_root
    stack = data.load_stack(root, "Confocal_FISH", 3)
    assert stack.shape == (12, 64, 64) and stack.dtype == np.uint8
    assert not stack.flags.writeable


# ---- references ---------------------------------------------------------------------------

def test_loo_reference_matches_explicit_mean():
    rng = np.random.default_rng(1)
    stack = rng.integers(1, 255, (7, 5, 6), dtype=np.uint8)
    for k in (0, 3, 6):
        expected = np.delete(stack, k, axis=0).astype(np.float64).mean(axis=0) - data.BLACK
        np.testing.assert_allclose(data.loo_reference(stack, k), expected, atol=1e-4)


def test_loo_reference_is_independent_of_frame_k():
    stack = np.full((4, 3, 3), 10, np.uint8)
    changed = stack.copy()
    changed[2] = 200
    np.testing.assert_array_equal(data.loo_reference(stack, 2), data.loo_reference(changed, 2))


def test_saturated_mask():
    stack = np.full((3, 2, 2), 50, np.uint8)
    stack[1, 0, 1] = 255
    assert data.saturated_mask(stack).tolist() == [[False, True], [False, False]]


# ---- noise model --------------------------------------------------------------------------

def test_fit_recovers_known_gain_and_read_noise(fake_root):
    root, _ = fake_root
    means, variances = [], []
    for f in range(1, 15):
        m, v = pixel_moments(data.load_stack(root, "Confocal_FISH", f))
        means.append(m); variances.append(v)
    c, med, n = binned(np.concatenate(means), np.concatenate(variances), min_count=50)
    model = fit_line(c, med, n)
    assert model.gain == pytest.approx(synthetic.GAIN, rel=0.1)
    # rounding to whole DN adds 1/12 DN^2 to the read variance
    assert model.read_var == pytest.approx(synthetic.READ_SD ** 2 + 1 / 12, abs=0.6)


@pytest.mark.parametrize("photons", [5, 20, 100])
def test_gat_makes_noise_unit_variance(photons):
    model = NoiseModel(gain=4.0, read_var=1.0)
    rng = np.random.default_rng(0)
    dn = 4.0 * rng.poisson(photons, 200_000) + rng.standard_normal(200_000)
    assert gat_forward(dn, model).std() == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("photons", [1, 2, 10, 100])
def test_gat_inverse_is_unbiased(photons):
    """An ideal denoiser outputs E[D]; inverting it must give back the true mean."""
    model = NoiseModel(gain=4.0, read_var=1.0)
    rng = np.random.default_rng(0)
    dn = 4.0 * rng.poisson(photons, 400_000) + rng.standard_normal(400_000)
    recovered = gat_inverse(np.array([gat_forward(dn, model).mean()]), model)[0] / 4.0
    assert recovered == pytest.approx(photons, rel=0.03, abs=0.05)


# ---- scores -------------------------------------------------------------------------------

def test_psnr_known_value():
    ref = np.zeros((10, 10), np.float32)
    assert metrics.psnr(ref, ref + 2.55) == pytest.approx(40.0, abs=1e-6)   # error 1% of the peak


def test_psnr_mask_skips_pixels():
    ref = np.zeros((2, 2), np.float32)
    est = np.array([[2.55, 2.55], [2.55, 100.0]], np.float32)
    mask = np.array([[True, True], [True, False]])
    assert metrics.psnr(ref, est, mask) == pytest.approx(40.0, abs=1e-6)


def test_bootstrap_interval_contains_mean():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    lo, hi = metrics.bootstrap_ci(v)
    assert lo < v.mean() < hi


def test_corrected_psnr_matches_truth_on_known_answer(tmp_path):
    """Synthetic fields have a known clean image: the leave-one-out score, corrected for the
    reference's own noise, must agree with the score against the truth."""
    from fmd_denoise.baselines import bm3d_gat
    cleans = synthetic.make(tmp_path, configs=("Confocal_FISH",), n_fields=20, n_frames=50, size=64, seed=3)
    model = NoiseModel(gain=synthetic.GAIN, read_var=synthetic.READ_SD ** 2 + 1 / 12)
    stack = data.load_stack(tmp_path, "Confocal_FISH", 17)
    clean = cleans[("Confocal_FISH", 17)]
    mask = ~data.saturated_mask(stack)
    y, ref = data.signal(stack[0]), data.loo_reference(stack, 0)
    for est in (y, bm3d_gat(y, model)):
        truth = metrics.psnr(clean, est, mask)
        assert metrics.psnr_corrected(ref, est, model, 49, mask) == pytest.approx(truth, abs=0.25)
        assert metrics.psnr(ref, est, mask) < truth          # uncorrected is pessimistic


# ---- Noise2Noise ---------------------------------------------------------------------------

def test_pair_sampler_uses_only_training_fields_and_distinct_frames(fake_root):
    from fmd_denoise.n2n import PairSampler
    root, _ = fake_root
    sampler = PairSampler(root, ["Confocal_FISH"])
    assert len(sampler.stacks["Confocal_FISH"]) == len(data.TRAIN_FIELDS) - 1      # field 9 excluded
    x_in, x_tg = sampler.sample(16, 32, np.random.default_rng(0))
    assert x_in.shape == x_tg.shape == (16, 1, 32, 32)
    assert all(not np.array_equal(a, b) for a, b in zip(x_in, x_tg))   # two different noisy frames


def test_pair_sampler_refuses_test_fields(fake_root):
    from fmd_denoise.n2n import PairSampler
    root, _ = fake_root
    with pytest.raises(ValueError):
        PairSampler(root, ["Confocal_FISH"], fields=(1, 17))


def test_denoise_keeps_shape_for_any_size():
    import torch
    from fmd_denoise.n2n import SmallUNet, denoise
    torch.manual_seed(0)
    out = denoise(SmallUNet(), np.zeros((37, 50), np.float32), "cpu")
    assert out.shape == (37, 50)


# ---- spot detection ------------------------------------------------------------------------

def _spot_image(points, amp=60.0, size=64):
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    img = np.zeros((size, size), np.float32)
    for r, c in points:
        img += amp * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.2 ** 2))
    return img


def test_detect_finds_known_spots_and_nothing_else():
    from fmd_denoise import spots
    pts = [(10, 10), (10, 40), (30, 25), (50, 50)]
    img = _spot_image(pts)
    det = spots.detect(img, T=5.0)
    assert sorted(map(tuple, det)) == sorted(pts)


def test_match_is_one_to_one_within_radius():
    from fmd_denoise import spots
    ref = np.array([[10, 10], [20, 20]])
    det = np.array([[11, 10], [10, 11], [40, 40]])       # two near the first spot, one far away
    mr, md = spots.match(ref, det)
    assert list(mr) == [0] and len(md) == 1               # one match only; the far one is false


def test_score_counts_missed_false_and_dimmed():
    from fmd_denoise import spots
    pts = [(10, 10), (10, 40), (30, 25), (50, 50)]
    ref = _spot_image(pts)
    out = _spot_image(pts[:3] + [(40, 10)]) * 0.5          # one lost, one invented, all half as bright
    s, *_ = spots.score(out, np.array(pts), spots.spot_sums(ref, np.array(pts)), T=5.0)
    assert s["recall"] == pytest.approx(0.75) and s["false"] == 1
    assert s["brightness"] == pytest.approx(0.5, abs=0.01)


def test_background_mask_keeps_away_from_signal():
    from fmd_denoise import spots
    ref = np.zeros((40, 40), np.float32)
    ref[20, 20] = 50.0
    bg = spots.background_mask(ref, level=1.0, margin=4)
    assert not bg[16:25, 16:25].any() and bg[5, 5]


def test_half_references_are_disjoint_and_exclude_frame_k():
    stack = np.arange(7, dtype=np.uint8)[:, None, None] * np.ones((7, 2, 2), np.uint8)   # frame i has value i
    a, b = data.half_references(stack, 3)
    # others = 0,1,2,4,5,6 -> halves 0,2,5 and 1,4,6
    assert a[0, 0] == pytest.approx(np.mean([0, 2, 5]) - data.BLACK)
    assert b[0, 0] == pytest.approx(np.mean([1, 4, 6]) - data.BLACK)


def test_stable_points_keep_only_spots_in_both_halves():
    from fmd_denoise import spots
    ref = np.array([[10, 10], [20, 20], [30, 30]])
    a = np.array([[10, 11], [20, 20]])
    b = np.array([[11, 10], [40, 40]])
    assert spots.stable_points(ref, a, b).tolist() == [[10, 10]]


def test_choose_k_rises_until_halves_agree():
    """Two half-references of the same spots under independent noise: a low k detects noise peaks
    that differ between halves, so the chosen k must be above the lowest one."""
    from fmd_denoise import spots
    rng = np.random.default_rng(0)
    clean = _spot_image([(10, 10), (10, 40), (30, 25), (50, 50)], amp=30)
    halves = [(clean + rng.normal(0, 1.0, clean.shape), clean + rng.normal(0, 1.0, clean.shape)) for _ in range(2)]
    refs = [(a + b) / 2 for a, b in halves]
    k, T, tried = spots.choose_k(refs, halves, target=0.9)
    assert k > spots.K_GRID[0] and tried[-1]["f1"] >= 0.9


# ---- deployment --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A randomly initialised U-Net exported to ONNX: tests the export, not the training."""
    import torch
    from fmd_denoise import deploy
    from fmd_denoise.n2n import SmallUNet
    torch.manual_seed(0)
    net = SmallUNet().eval()
    path = deploy.export(net, tmp_path_factory.mktemp("onnx") / "n2n.onnx")
    return net, path


def test_onnx_export_matches_pytorch_at_any_size(exported):
    import onnxruntime as ort
    from fmd_denoise import deploy
    from fmd_denoise.n2n import denoise
    net, path = exported
    assert not list(path.parent.glob("*.data"))                 # weights inside the one file
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for shape in [(64, 64), (66, 97)]:                         # the second needs padding
        raw = rng.integers(1, 255, shape).astype(np.float32)
        expected = denoise(net, raw - data.BLACK, "cpu") + data.BLACK
        np.testing.assert_allclose(deploy.run(session, raw), expected, atol=1e-3)


def test_command_line_tool_processes_a_folder(exported, tmp_path):
    import subprocess
    import sys
    import cv2
    _, model = exported
    (tmp_path / "in").mkdir()
    (tmp_path / "ref").mkdir()
    rng = np.random.default_rng(1)
    frame = rng.integers(1, 60, (48, 52)).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "in" / "a.png"), frame)
    (tmp_path / "in" / "desktop.ini").write_text("")            # ignored
    np.save(tmp_path / "ref" / "a.npy", np.full((48, 52), 20, np.float16))
    repo = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, str(repo / "denoise_fmd.py"), str(tmp_path / "in"), str(tmp_path / "out"),
                          "--model", str(model), "--reference", str(tmp_path / "ref")],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "PSNR against the reference" in run.stdout
    out = cv2.imread(str(tmp_path / "out" / "a.png"), cv2.IMREAD_UNCHANGED)
    assert out.shape == (48, 52) and out.dtype == np.uint8
    assert (tmp_path / "out" / "a_16bit.png").exists() and (tmp_path / "out" / "a_before_after.png").exists()
