<<<<<<< HEAD
# Assignment 2 – Filtering via the Frequency Domain

## Requirements
Python 3, `numpy`, `opencv-python` (only for reading/writing images and converting colour to gray), `matplotlib` (only for displaying images).

```
pip install numpy opencv-python matplotlib
```

## Usage
```
Filter -i input_img -s spectrum_img -f L|H -m I|B|G -h filter_img -j filtered_img -d spatial_filter -o final_img [-D diameter] [-n order] [-g gauss_img] [--no-display]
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
| `-d` | size of the square spatial Gaussian filter for step 9 (e.g. `5` → 5×5) |
| `-o` | final spatial-domain image J (always displayed; saved if given) |
| `-D` | *(extra)* filter diameter D in frequency samples; cutoff radius D0 = D/2. Default: 10% of the padded spectrum size |
| `-n` | *(extra)* Butterworth order (default 2) |
| `-g` | *(extra)* output of I convolved with the best Gaussian (default `<final_img>_gaussian.<ext>`) |
| `--no-display` | skip the display windows (batch runs) |

Example:
```
Filter -i test_image.png -s spec.png -f L -m B -h filt.png -j filt_spec.png -d 15 -o out.png -D 80
```

## Implementation notes
* **FFT/IFFT** are implemented by hand (`fft1d`, `fft2d`, `ifft2d`): an iterative radix-2 Cooley–Tukey FFT for power-of-two lengths, and the Bluestein (chirp-z) algorithm for any other length. The 2-D transform applies the 1-D transform to the rows and then to the columns. The IFFT uses the conjugation identity. Checked against `numpy.fft` to within about 1e-13.
* The image is zero-padded to 2M×2N to avoid wrap-around, and multiplied by (−1)^(x+y) to centre the spectrum.
* **Filters** (built by hand on the centred grid, with D(u,v) the distance from the centre):
  Ideal `D ≤ D0`; Butterworth `1/(1+(D/D0)^(2n))`; Gaussian `exp(−D²/2D0²)`; each high-pass filter is `1 − low-pass`.
* Power spectra are shown as `log(1+|F|²)` scaled to 0–255.
* **Step 9:** the spatial convolution (zero padding, same size as the input) is implemented by hand. The σ of a normalised d×d Gaussian kernel is chosen to minimise MSE(I∗G_σ, J), using a coarse log-spaced search followed by a golden-section search. The program prints σ, the MSE and the kernel.
  Note: if d is small compared with the blur of the frequency filter, the best d×d kernel is nearly flat (σ very large). With a larger d it converges to the analytic value σ ≈ 2M/(2πD0) for a Gaussian low-pass filter (e.g. D=80 on a 256×320 image gives σ ≈ 2.47 for d=15).
=======
# Digital-Image-Processing---curse-materials-and-assignments
This repo contains all the material summaries and assignments for the course Digital Image Processing at BGU.
>>>>>>> main
