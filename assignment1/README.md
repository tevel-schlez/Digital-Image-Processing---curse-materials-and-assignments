# Assignment 1 – Histogram Matching

## Requirements
Python 3, `numpy`, `opencv-python` (only for reading/writing images and converting colour to gray), `matplotlib` (only for displaying images and histograms).

```
pip install numpy opencv-python matplotlib
```

## Usage
```
HistMatch -s source_img -t target_img [-o output_folder] [--no-display]
```
(`HistMatch.bat` runs `py HistMatch.py` with the same arguments; you can also call `python HistMatch.py ...` directly.)

| Arg | Meaning |
|-----|---------|
| `-s` | source image (a colour image is converted to grayscale) |
| `-t` | target image (a colour image is converted to grayscale) |
| `-o` | *(optional)* folder for the result images, figures and mapping table (created if missing) |
| `--no-display` | skip the display windows (batch runs) |

Example, with the included test images:
```
py make_test_images.py          # writes images/source.png and images/target.png
HistMatch -s images/source.png -t images/target.png -o results
```

## Tests
```
py -m unittest -v test_histmatch
```
30 tests, using only the standard library:
* **Histogram:** compared with `np.bincount`; the CDF is checked as well.
* **Equalization:** checked against an exact `fractions.Fraction` reference, and against `cv2.equalizeHist` as an outside reference only (within ±3, because OpenCV uses a slightly different formula).
* **Exact arithmetic:**
  * exact half-ties that round down (76.5 → 76) and up (25.5 → 26, 127.5 → 128);
  * values one pixel either side of a tie;
  * 300 random small histograms, where ties are common;
  * counts large enough that the products would overflow int64;
  * matching where the source and target CDFs are exactly equal but the images have different sizes.
* **Matching:** checked against an exact `Fraction` reference on random image pairs and random histograms with different pixel counts. Further checks:
  * matching an image to itself gives back the same image;
  * the mapping is monotonic;
  * output levels stay inside the levels the target uses;
  * the CDF error is at most the largest source bin;
  * matching to a uniform histogram gives about the same result as equalization.
* **Loading:** colour, 16-bit and missing-file inputs.
* **Banned functions:** a scan of the code confirms that no OpenCV histogram function is called.
* **Command line:** full runs, including the saved outputs and the error exit codes.

## What is displayed (the assignment's steps)
1. **Figure 1** – the source and target images (steps 1–2) with their histograms. The CDF is drawn in red.
2. **Figure 2** – both images after equalization, with their equalized histograms (step 3).
3. **Figure 3** – the source matched to the target (step 4), next to the target image and its histogram (step 5).
4. **Figure 4** *(extra)* – the transfer functions T(r), G(z) and the matching mapping z = G⁻¹(T(r)).

With `-o`, the program also saves `source_gray.png`, `target_gray.png`, `source_equalized.png`, `target_equalized.png`, `matched.png`, the four figures, and `matching_mapping.txt` (the 256-entry r → z table).

## Implementation notes
No OpenCV histogram function is used (`calcHist`, `equalizeHist`, `LUT`, CLAHE, …). Everything is written with plain NumPy:

* **Histogram** – `n_k` = number of pixels with level k, for k = 0..255. It is normalized to `p(r_k) = n_k / MN`.
* **CDF** – running sum of `p(r_k)`. This floating-point CDF is used only for the plots and the printed metrics.
* **Equalization** – `s_k = round(255 · c_k / N)`, applied as a lookup table. Here `c_k` is the cumulative pixel count up to level k and `N` is the number of pixels. It is computed exactly with integer quotient and remainder, and an exact half rounds to the even neighbour (the same rule as `np.round`). Summing floating-point bins can push an exact half over the boundary: with counts {0: 1, 1: 2, 2: 7}, 255 · 3/10 = 76.5 should round to 76, but the float sum gives 76.50000000000001, which rounds to 77.
* **Matching** (Gonzalez & Woods):
  1. `T(r) = round(255 · CDF_source(r))`, which equalizes the source.
  2. `G(z) = round(255 · CDF_target(z))`, which equalizes the target.
  3. For every r, `z = G⁻¹(T(r))`: the smallest z with `G(z) ≥ T(r)`. G is non-decreasing and G(255) = 255, so a z always exists.
  4. The source pixels are mapped through r → z.

  In step 3, T and G are compared **before** rounding to integers, so the 255 factor cancels and the comparison is CDF_target(z) ≥ CDF_source(r). The comparison is exact, with no epsilon: it cross-multiplies the integer counts, `c_t[z] · N_s ≥ c_s[r] · N_t`, so it also works when the source and target have different pixel counts. Python integers have arbitrary precision, so these products can't overflow. Rounding first would cause two errors:
  * Neighbouring source levels can merge, so matching an image to itself would not give back the same image.
  * Rare dark pixels in a large image get T(r) = round(255·ε) = 0, so they map to level 0 even when the target has no pixels there.
* The program prints the mean and standard deviation of the source, target and matched images. It also prints two distances to the target: the max CDF difference and the L1 histogram distance, for the source before matching and after.

### Why the matched histogram has gaps
Matching is a point operation: every source level goes to one output level. If the source uses only K distinct levels, the result can have at most K distinct levels. So the matched histogram is a "comb" whose envelope and CDF follow the target, but it can't equal the target bin by bin. On the test images the source uses about 80 levels. The max CDF difference to the target drops from 0.94 to 0.03, while the L1 bin distance only drops from 1.88 to 0.88.
