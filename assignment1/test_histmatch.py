"""Tests for HistMatch.py.  Run:  py -m unittest -v test_histmatch"""
import os
import re
import subprocess
import sys
import tempfile
import tokenize
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import HistMatch as H  # noqa: E402

RNG = np.random.default_rng(0)


def rand_img(lo=0, hi=256, shape=(64, 80)):
    return RNG.integers(lo, hi, shape, dtype=np.uint8)


def ref_match(src, tgt):
    """Independent reference: map each r to the smallest z with CDF_t(z) >= CDF_s(r)."""
    cs = np.cumsum(np.bincount(src.ravel(), minlength=256)) / src.size
    ct = np.cumsum(np.bincount(tgt.ravel(), minlength=256)) / tgt.size
    z = np.searchsorted(ct, cs - 1e-12, side="left").clip(0, 255)
    return z[src].astype(np.uint8)


def cdf(img):
    return np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size


class TestHistogram(unittest.TestCase):
    def test_matches_bincount(self):
        for img in (rand_img(), rand_img(30, 90), np.zeros((5, 7), np.uint8)):
            np.testing.assert_array_equal(
                H.compute_histogram(img), np.bincount(img.ravel(), minlength=256))

    def test_sum_and_length(self):
        img = rand_img()
        h = H.compute_histogram(img)
        self.assertEqual(len(h), 256)
        self.assertEqual(h.sum(), img.size)

    def test_cdf_properties(self):
        c = H.compute_cdf(H.compute_histogram(rand_img(40, 120)))
        self.assertTrue(np.all(np.diff(c) >= -1e-15))
        self.assertAlmostEqual(c[-1], 1.0, places=12)
        self.assertEqual(c[39], 0.0)


class TestEqualization(unittest.TestCase):
    def test_formula(self):
        img = rand_img(50, 100)
        eq, h_eq, mapping = H.equalize(img)
        expected = np.round(255 * cdf(img)).astype(np.uint8)[img]
        np.testing.assert_array_equal(eq, expected)
        np.testing.assert_array_equal(h_eq, np.bincount(eq.ravel(), minlength=256))

    def test_close_to_opencv_reference(self):
        # cv2.equalizeHist is used ONLY as an outside reference in the tests;
        # it uses a slightly different formula (cdf - cdf_min), so allow a small gap
        img = (RNG.normal(80, 15, (128, 128)).clip(0, 255)).astype(np.uint8)
        eq, _, _ = H.equalize(img)
        diff = np.abs(eq.astype(int) - cv2.equalizeHist(img).astype(int))
        self.assertLessEqual(diff.max(), 3)

    def test_spreads_range_and_is_monotonic(self):
        img = rand_img(60, 80, (100, 100))
        eq, _, mapping = H.equalize(img)
        self.assertGreater(eq.max() - eq.min(), 200)
        self.assertEqual(eq.max(), 255)
        self.assertTrue(np.all(np.diff(mapping) >= 0))

    def test_constant_image(self):
        img = np.full((10, 10), 77, np.uint8)
        eq, _, _ = H.equalize(img)
        self.assertTrue(np.all(eq == 255))


class TestMatching(unittest.TestCase):
    def test_against_reference(self):
        for _ in range(20):
            src = (RNG.normal(RNG.uniform(30, 200), RNG.uniform(5, 50), (60, 70))
                   .clip(0, 255).astype(np.uint8))
            tgt = (RNG.normal(RNG.uniform(30, 200), RNG.uniform(5, 50), (50, 90))
                   .clip(0, 255).astype(np.uint8))
            matched, _, _ = H.match_histograms(src, tgt)
            np.testing.assert_array_equal(matched, ref_match(src, tgt))

    def test_match_to_itself_is_identity(self):
        img = rand_img(20, 200)
        matched, _, _ = H.match_histograms(img, img)
        np.testing.assert_array_equal(matched, img)

    def test_mapping_is_monotonic(self):
        _, _, m = H.match_histograms(rand_img(0, 60), rand_img(100, 256))
        self.assertTrue(np.all(np.diff(m) >= 0))

    def test_output_levels_lie_in_target_support(self):
        # target uses only levels 100..180; the output must not leave that range,
        # even when a large source has a few rare pixels at the dark end
        src = np.full((400, 400), 50, np.uint8)
        src[0, :3] = 0
        src[1, :] = rand_img(0, 256, (400,))
        tgt = rand_img(100, 181, (300, 300))
        matched, _, _ = H.match_histograms(src, tgt)
        self.assertGreaterEqual(matched.min(), 100)
        self.assertLessEqual(matched.max(), 180)

    def test_cdf_of_result_follows_target(self):
        src = (RNG.normal(50, 10, (200, 200)).clip(0, 255)).astype(np.uint8)
        tgt = (RNG.normal(170, 30, (150, 150)).clip(0, 255)).astype(np.uint8)
        matched, _, _ = H.match_histograms(src, tgt)
        # a source level cannot be split, so the CDF error is bounded by the
        # largest source bin mass (about 0.04 for N(50, 10)) - and not more
        max_bin = np.bincount(src.ravel()).max() / src.size
        self.assertLessEqual(np.abs(cdf(matched) - cdf(tgt)).max(), max_bin + 1e-12)
        self.assertAlmostEqual(matched.mean(), tgt.mean(), delta=2)
        self.assertAlmostEqual(matched.std(), tgt.std(), delta=2)

    def test_match_to_uniform_is_like_equalization(self):
        src = (RNG.normal(90, 20, (200, 200)).clip(0, 255)).astype(np.uint8)
        uniform = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
        matched, _, _ = H.match_histograms(src, uniform)
        eq, _, _ = H.equalize(src)
        self.assertLessEqual(np.abs(matched.astype(int) - eq.astype(int)).max(), 1)

    def test_shape_and_dtype_preserved_with_different_sizes(self):
        src, tgt = rand_img(shape=(33, 47)), rand_img(shape=(120, 10))
        matched, h, _ = H.match_histograms(src, tgt)
        self.assertEqual(matched.shape, src.shape)
        self.assertEqual(matched.dtype, np.uint8)
        self.assertEqual(h.sum(), src.size)

    def test_constant_images(self):
        matched, _, _ = H.match_histograms(np.full((8, 8), 10, np.uint8),
                                           np.full((5, 5), 200, np.uint8))
        self.assertTrue(np.all(matched == 200))


class TestLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_color_converted_to_gray(self):
        p = os.path.join(self.d, "c.png")
        cv2.imwrite(p, RNG.integers(0, 256, (20, 30, 3), dtype=np.uint8))
        img = H.load_gray(p)
        self.assertEqual(img.shape, (20, 30))
        self.assertEqual(img.dtype, np.uint8)

    def test_16bit_rescaled(self):
        p = os.path.join(self.d, "w.png")
        cv2.imwrite(p, np.linspace(0, 65535, 400).astype(np.uint16).reshape(20, 20))
        img = H.load_gray(p)
        self.assertEqual(img.dtype, np.uint8)
        self.assertEqual((img.min(), img.max()), (0, 255))

    def test_missing_file_exits(self):
        with self.assertRaises(SystemExit) as cm:
            H.load_gray(os.path.join(self.d, "nope.png"))
        self.assertEqual(cm.exception.code, 1)


class TestNoOpenCVHistogramFunctions(unittest.TestCase):
    def test_source_uses_only_allowed_cv2_calls(self):
        # look only at real code tokens, not at strings/comments that name the banned functions
        with open(os.path.join(HERE, "HistMatch.py"), encoding="utf-8") as f:
            toks = [t for t in tokenize.generate_tokens(f.readline)
                    if t.type not in (tokenize.STRING, tokenize.COMMENT)]
        code = "".join(t.string for t in toks)
        used = set(re.findall(r"cv2\.(\w+)", code))
        allowed = {"imread", "imwrite", "cvtColor", "error",
                   "IMREAD_UNCHANGED", "COLOR_BGR2GRAY", "COLOR_BGRA2GRAY"}
        self.assertTrue(used <= allowed, f"unexpected cv2 usage: {used - allowed}")


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, MPLBACKEND="Agg")
        return subprocess.run([sys.executable, os.path.join(HERE, "HistMatch.py"), *args],
                              capture_output=True, text=True, env=env)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            s, t = os.path.join(d, "s.png"), os.path.join(d, "t.png")
            cv2.imwrite(s, rand_img(20, 90, (60, 80)))
            cv2.imwrite(t, rand_img(120, 250, (70, 50)))
            out = os.path.join(d, "out", "nested")
            r = self.run_cli("-s", s, "-t", t, "-o", out, "--no-display")
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in ("source_gray.png", "target_gray.png", "source_equalized.png",
                         "target_equalized.png", "matched.png", "matching_mapping.txt",
                         "fig1_input_histograms.png", "fig2_equalized_histograms.png",
                         "fig3_matched_vs_target.png", "fig4_transfer_functions.png"):
                self.assertTrue(os.path.isfile(os.path.join(out, name)), name)
            saved = cv2.imread(os.path.join(out, "matched.png"), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(
                saved, ref_match(cv2.imread(s, 0), cv2.imread(t, 0)))
            table = np.loadtxt(os.path.join(out, "matching_mapping.txt"), dtype=int)
            self.assertEqual(table.shape, (256, 2))

    def test_no_output_no_display(self):
        with tempfile.TemporaryDirectory() as d:
            s = os.path.join(d, "s.png")
            cv2.imwrite(s, rand_img())
            r = self.run_cli("-s", s, "-t", s, "--no-display")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("matched", r.stdout)

    def test_bad_input_and_missing_args(self):
        r = self.run_cli("-s", "missing.png", "-t", "missing.png", "--no-display")
        self.assertEqual(r.returncode, 1)
        self.assertIn("cannot read", r.stderr)
        self.assertNotEqual(self.run_cli("-s", "x.png").returncode, 0)


if __name__ == "__main__":
    unittest.main()
