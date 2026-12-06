# Digital-Image-Processing---curse-materials-and-assignments
This repo contains all the material summaries and assignments for the course Digital Image Processing at BGU.

# Assignment 2 – Filtering via the Frequency Domain

## Requirements
Python 3, `numpy`, `opencv-python` (only for reading/writing images and converting colour to gray), `matplotlib` (only for displaying images).

```
pip install numpy opencv-python matplotlib
```

## Usage
```
Filter -i input_img -s spectrum_img -f L|H -m I|B|G -h filter_img -j filtered_img -d spatial_filter -o final_img [-n order] [-g gauss_img] [--no-display]
```
(`Filter.bat` runs `py Filter.py` with the same arguments; you can also call `python Filter.py ...` directly.)

| Arg | Meaning |
|-----|---------|
| `-i` | input image (a colour image is converted to grayscale) |
| `-s` | power spectrum of I (always displayed; saved if given) |
| `-f` | `L` low-pass / `H` high-pass |
| `-m` | `I` Ideal / `B` Butterworth / `G` Gaussian |
| `-h` | filter image (always displayed; saved if given) |
| `-j` | power spectrum of the filtered image I_F (always displayed; saved if given) |
| `-d` | positive integer d with two uses (see below): the frequency-filter cutoff radius in step 3, and the spatial Gaussian kernel size in step 9. Default 5 for both |
| `-o` | final spatial-domain image J (always displayed; saved if given) |
| `-n` | *(extra)* Butterworth order (default 2) |
| `-g` | *(extra)* output of I convolved with the best Gaussian (default `<final_img>_gaussian.<ext>`) |
| `--no-display` | skip the display windows (batch runs) |

Every output path must end in an image extension that OpenCV can write (`.png`, `.jpg`, `.bmp`, `.tif`, `.webp`, …). Missing output folders are created. If an output cannot be saved (no or unsupported extension, folder cannot be created), the program prints a short error and exits with status 1.

### The two uses of `-d`
As clarified by the lecturer, the same value d is used in two places:

1. **Step 3, every run (low- and high-pass, Ideal/Butterworth/Gaussian):** d is the cutoff radius **D0 = d**, measured in frequency bins from the centre of the padded spectrum. The diameter of the pass/stop region is **D = 2d**. Example: `-d 5` gives D0 = 5 and D = 10.
2. **Step 9, low-pass runs only:** d is the size of the square spatial Gaussian kernel. Example: `-d 5` gives a 5×5 kernel. Step 9 is skipped for high-pass runs.

`-d` must be a positive integer for every run. If it is omitted, d = 5 is used for both purposes. The program prints the effective radius and diameter, e.g. `radius D0=25 bins (from -d), diameter D=50`.

Example:
```
Filter -i test_image.webp -s spec.png -f L -m G -h filt.png -j filt_spec.png -d 25 -o out.png
```
This builds a Gaussian low-pass filter with D0 = 25 (D = 50), fits a 25×25 spatial Gaussian, and saves `spec.png`, `filt.png`, `filt_spec.png`, `out.png` and `out_gaussian.png`. On `test_image.webp` the measured fit is σ ≈ 3.95.

## Implementation notes
* **FFT/IFFT** are implemented by hand (`fft1d`, `fft2d`, `ifft2d`): an iterative radix-2 Cooley–Tukey FFT for power-of-two lengths, and the Bluestein (chirp-z) algorithm for any other length. The 2-D transform applies the 1-D transform to the rows and then to the columns. The IFFT uses the conjugation identity. Checked against `numpy.fft` to within about 1e-13.
* The image is zero-padded to P×Q = 2M×2N and multiplied by (−1)^(x+y) to centre the spectrum. Multiplying DFTs performs *circular* convolution, so the padding reduces wrap-around artifacts at the borders but does not guarantee to remove them completely. The filters are defined directly in the frequency domain, and their spatial responses are not limited to M×N. The Ideal filter's response in particular has slowly decaying ringing tails, so some energy can still wrap around.
* **Filters** (built by hand on the centred grid, with D(u,v) the distance from the centre in frequency bins and D0 = d):
  Ideal `D ≤ D0`; Butterworth `1/(1+(D/D0)^(2n))`, which is 0.5 at D = D0; Gaussian `exp(−D²/2D0²)`, which is e^−½ ≈ 0.607 at D = D0. Each high-pass filter is `1 − low-pass`.
* Power spectra are shown as `log(1+|F|²)` scaled to 0–255.
* **Step 9:** the spatial convolution (zero padding, same size as the input) is implemented by hand. The σ of a normalised d×d Gaussian kernel is chosen to minimise MSE(I∗G_σ, J), using a coarse log-spaced search followed by a golden-section search over σ ∈ [0.05, max(4d, 1)]. The program prints σ, the MSE and the kernel.

### Gaussian low-pass: analytic σ vs fitted σ
A Gaussian low-pass filter `exp(−D²/2D0²)` on a P×Q grid corresponds to a spatial Gaussian with σ = P/(2π·D0) along the rows and σ = Q/(2π·D0) along the columns. For `test_image.webp` (256×320, padded to 512×640) with `-d 25` (D0 = 25):

* σ_rows = 512/(2π·25) ≈ 3.26
* σ_cols = 640/(2π·25) ≈ 4.07

The two values differ because the mask is a circle in frequency-*bin* coordinates. On a rectangular grid, one bin along the 512-sample axis is 1/512 cycles per pixel, while one bin along the 640-sample axis is 1/640 cycles per pixel. The same radius D0 therefore means a higher physical cutoff along the rows, which gives less blur, than along the columns. Step 9 fits one σ shared by both axes, so it cannot match either analytic value exactly. With a 25×25 kernel the measured fit is σ ≈ 3.95, between the two analytic values. That number is the result for this image and this command, not a value given by either formula or guaranteed for other images.

### Small d and the σ search limit
Because one d sets both values, a small d means a narrow frequency filter (strong blur, analytic σ ≈ 2M/(2πd)) and also a small kernel. For example, `-d 5` on `test_image.webp` corresponds to σ ≈ 16–20 pixels, which a 5×5 kernel cannot represent. The best d×d kernel is then nearly flat: σ runs to the upper end of the search range, max(4d, 1), and the weights are almost uniform. The program prints a warning when this happens: the reported σ is set by the search range, not a true optimum. On `test_image.webp` with a Gaussian low-pass filter, every d ≤ 15 hits the limit (e.g. `-d 5` gives σ = 20), and d ≥ 17 gives a fit inside the range.

### Even kernel sizes
An even d has no centre pixel. The kernel is anchored at index d//2 of the flipped kernel, so the result is shifted by half a pixel. The program prints a note in that case.
