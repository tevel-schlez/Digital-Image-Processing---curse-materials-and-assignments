"""
Digital Image Processing - Assignment 2
Fourier Transform & Filtering in the Frequency Domain.

Usage:
    Filter -i input_img -s spectrum_img -f L|H -m I|B|G -h filter_img
           -j filtered_img -d spatial_filter -o final_img
           [-n order] [-g gauss_img] [--no-display]

Pipeline:
    1. Load I (convert to grayscale) and transform to the frequency domain (own FFT).
    2. Display/save the power spectrum.
    3. Build a low/high-pass Ideal/Butterworth/Gaussian filter F with cutoff
       radius D0 = d frequency bins (diameter D = 2d), d given by -d.
    4. Display/save F.
    5. IF = F * FFT(I).
    6. Display/save the power spectrum of IF.
    7. J = IFFT(IF) (own IFFT).
    8. Display/save J.
    9. (Low-pass only) find the d x d spatial Gaussian kernel whose convolution
       with I is closest (minimum MSE) to J; convolution is implemented by hand.

OpenCV is used ONLY for reading/writing image files and for the RGB->gray
conversion. FFT/IFFT, the frequency filters and the spatial convolution are all
implemented below with plain NumPy array arithmetic (no np.fft, no cv2 filters).
"""

import argparse
import os
import sys

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# FFT / IFFT (own implementation)
# ----------------------------------------------------------------------------

def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _bit_reverse_indices(n):
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def _fft_radix2(x):
    """Iterative Cooley-Tukey radix-2 FFT along the last axis (len must be 2^k).
    Vectorised over all leading axes."""
    n = x.shape[-1]
    if n == 1:
        return x.astype(np.complex128)
    x = x[..., _bit_reverse_indices(n)].astype(np.complex128)
    lead = x.shape[:-1]
    m = 2
    while m <= n:
        half = m // 2
        w = np.exp(-2j * np.pi * np.arange(half) / m)          # twiddle factors
        x = x.reshape(*lead, n // m, m)
        even = x[..., :half]
        odd = x[..., half:] * w
        x = np.concatenate((even + odd, even - odd), axis=-1)
        m *= 2
    return x.reshape(*lead, n)


def _fft_bluestein(x):
    """Bluestein (chirp-z) FFT for arbitrary length, along the last axis.
    Re-expresses the DFT as a convolution evaluated with radix-2 FFTs."""
    n = x.shape[-1]
    k = np.arange(n)
    # k^2 mod 2n keeps the chirp argument small (numerical accuracy)
    chirp = np.exp(-1j * np.pi * ((k * k) % (2 * n)) / n)
    m = _next_pow2(2 * n - 1)
    a = np.zeros(x.shape[:-1] + (m,), dtype=np.complex128)
    a[..., :n] = x * chirp
    b = np.zeros(m, dtype=np.complex128)
    b[:n] = np.conj(chirp)
    b[m - n + 1:] = np.conj(chirp[1:])[::-1]
    conv = _ifft_radix2(_fft_radix2(a) * _fft_radix2(b))
    return conv[..., :n] * chirp


def _ifft_radix2(X):
    n = X.shape[-1]
    return np.conj(_fft_radix2(np.conj(X))) / n


def fft1d(x):
    """1-D DFT along the last axis, any length."""
    x = np.asarray(x, dtype=np.complex128)
    if _is_pow2(x.shape[-1]):
        return _fft_radix2(x)
    return _fft_bluestein(x)


def ifft1d(X):
    """1-D inverse DFT along the last axis (via conjugation trick)."""
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft1d(np.conj(X))) / X.shape[-1]


def fft2d(img):
    """2-D DFT = 1-D DFT on every row, then on every column (separability)."""
    rows = fft1d(img)                 # transform along x (columns index)
    return fft1d(rows.T).T            # transform along y


def ifft2d(F):
    rows = ifft1d(F)
    return ifft1d(rows.T).T


# ----------------------------------------------------------------------------
# Frequency-domain filters (own implementation)
# ----------------------------------------------------------------------------

def distance_grid(P, Q):
    """D(u,v): distance of every frequency sample from the centre (P/2, Q/2)
    of the centred spectrum."""
    u = np.arange(P) - P / 2.0
    v = np.arange(Q) - Q / 2.0
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def make_filter(P, Q, ftype, fmode, radius, order=2):
    """Build a centred PxQ low-pass/high-pass filter.
    radius: cutoff radius D0 in frequency bins (the diameter of the pass/stop
    region is 2*D0).
    """
    D0 = float(radius)
    D = distance_grid(P, Q)
    if fmode == 'I':                                    # Ideal
        low = (D <= D0).astype(np.float64)
    elif fmode == 'B':                                  # Butterworth of order n
        low = 1.0 / (1.0 + (D / D0) ** (2 * order))
    elif fmode == 'G':                                  # Gaussian
        low = np.exp(-(D ** 2) / (2.0 * D0 ** 2))
    else:
        raise ValueError("filter mode must be I, B or G")
    if ftype == 'L':
        return low
    if ftype == 'H':
        return 1.0 - low        # HP = 1 - LP (exact for I, B and G)
    raise ValueError("filter type must be L or H")


# ----------------------------------------------------------------------------
# Spatial filtering (own implementation)
# ----------------------------------------------------------------------------

def convolve2d(img, kernel):
    """2-D convolution with zero padding, output the same size as img.
    Implemented as a sum of shifted, weighted copies of the padded image."""
    img = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]     # flip -> convolution
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    H, W = img.shape
    padded = np.zeros((H + kh - 1, W + kw - 1))
    padded[ph:ph + H, pw:pw + W] = img
    out = np.zeros((H, W))
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:
                out += k[i, j] * padded[i:i + H, j:j + W]
    return out


def convolve_separable(img, k1d):
    """Convolution with the separable kernel k1d (outer) k1d: rows then columns."""
    img = np.asarray(img, dtype=np.float64)
    k = np.asarray(k1d, dtype=np.float64)[::-1]
    n = len(k)
    p = n // 2
    H, W = img.shape
    pad = np.zeros((H, W + n - 1))
    pad[:, p:p + W] = img
    tmp = np.zeros((H, W))
    for j in range(n):
        tmp += k[j] * pad[:, j:j + W]
    pad = np.zeros((H + n - 1, W))
    pad[p:p + H, :] = tmp
    out = np.zeros((H, W))
    for i in range(n):
        out += k[i] * pad[i:i + H, :]
    return out


def gaussian_kernel_1d(size, sigma):
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_kernel_2d(size, sigma):
    g = gaussian_kernel_1d(size, sigma)
    return np.outer(g, g)


def sigma_search_max(size):
    """Upper bound of the sigma search in best_gaussian(). Beyond it a size x size
    normalised Gaussian kernel is essentially a box (uniform weights)."""
    return max(4.0 * size, 1.0)


def best_gaussian(img, target, size, sigma_min=0.05):
    """Find sigma minimising MSE(conv(img, G_sigma), target) for a size x size
    normalised Gaussian kernel. Coarse log-spaced search + golden-section refinement."""
    def mse(s):
        return np.mean((convolve_separable(img, gaussian_kernel_1d(size, s)) - target) ** 2)

    sigma_max = sigma_search_max(size)
    grid = np.geomspace(sigma_min, sigma_max, 60)
    errs = np.array([mse(s) for s in grid])
    i = int(np.argmin(errs))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, len(grid) - 1)]

    gr = (np.sqrt(5) - 1) / 2          # golden-section search on [lo, hi]
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = mse(c), mse(d)
    for _ in range(40):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = mse(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = mse(d)
    sigma = (lo + hi) / 2.0
    best = mse(sigma)
    if errs[i] < best:                 # safety: keep the grid optimum if better
        sigma, best = grid[i], errs[i]
    return sigma, best


# ----------------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------------

def power_spectrum_image(F):
    """log(1 + |F|^2) scaled to 0..255 for display."""
    ps = np.log1p(np.abs(F) ** 2)
    return to_uint8(ps)


def to_uint8(a):
    a = np.asarray(a, dtype=np.float64)
    lo, hi = a.min(), a.max()
    if hi - lo < 1e-12:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.round(255.0 * (a - lo) / (hi - lo)).astype(np.uint8)


def clip_uint8(a):
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def save(path, img, what):
    """Write img to path if a path was requested. On any failure print a short
    error to stderr and exit with status 1 (no traceback)."""
    if not path:
        return
    hint = "use an image file extension such as .png, .jpg, .bmp, .tif or .webp"
    d = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as e:
        sys.exit(f"Error: cannot create output directory '{d}' for {what}: {e.strerror or e}")
    ext = os.path.splitext(path)[1]
    try:
        ok = cv2.imwrite(path, img)
    except cv2.error:
        ok = False
    if not ok:
        reason = "no file extension" if not ext else f"OpenCV cannot write '{ext}' files, or the file is not writable"
        sys.exit(f"Error: cannot save {what} to '{path}' ({reason}); {hint}.")
    print(f"  saved {what}: {path}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args(argv):
    p = argparse.ArgumentParser(
        prog='Filter', add_help=False,
        description='Frequency-domain filtering with own FFT/IFFT.')
    p.add_argument('--help', action='help', help='show this help message and exit')
    p.add_argument('-i', dest='input_img', required=True, help='input image')
    p.add_argument('-s', dest='spectrum_img', help='output: power spectrum of the input')
    p.add_argument('-f', dest='filter_type', required=True, type=str.upper,
                   choices=['L', 'H'], help='L = low-pass, H = high-pass')
    p.add_argument('-m', dest='filter_mode', required=True, type=str.upper,
                   choices=['I', 'B', 'G'], help='I = Ideal, B = Butterworth, G = Gaussian')
    p.add_argument('-h', dest='filter_img', help='output: filter image')
    p.add_argument('-j', dest='filtered_img',
                   help='output: power spectrum of the filtered image (frequency domain)')
    p.add_argument('-d', dest='spatial_filter', type=int, default=5,
                   help='positive integer d with two uses: (step 3) the frequency-filter cutoff '
                        'radius D0 = d frequency bins, diameter 2d, for every filter type and '
                        'mode; (step 9, low-pass only) the size of the d x d spatial Gaussian '
                        'kernel. E.g. -d 5 -> D0=5, D=10, 5x5 kernel. Default 5 (both uses)')
    p.add_argument('-o', dest='final_img', help='output: filtered image J in the spatial domain')
    p.add_argument('-n', dest='order', type=int, default=2, help='Butterworth order (default 2)')
    p.add_argument('-g', dest='gauss_img',
                   help='output: I convolved with the best spatial Gaussian '
                        '(default: <final_img>_gaussian.<ext>)')
    p.add_argument('--no-display', action='store_true', help='do not open display windows')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.spatial_filter < 1:        # used by step 3 (all runs) and step 9
        sys.exit("Error: -d must be a positive integer (it is the filter radius "
                 "and the spatial kernel size)")

    # 1. Load the image as grayscale --------------------------------------------
    raw = cv2.imread(args.input_img, cv2.IMREAD_UNCHANGED)
    if raw is None:
        sys.exit(f"Cannot read image '{args.input_img}'")
    if raw.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if raw.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        raw = cv2.cvtColor(raw, code)
    if raw.dtype != np.uint8:          # e.g. 16-bit images -> 0..255
        raw = to_uint8(raw)
    I = raw.astype(np.float64)
    M, N = I.shape
    print(f"Input: {args.input_img}  ({M}x{N})")

    # Zero-pad to P x Q = 2M x 2N to avoid wrap-around (circular convolution),
    # and multiply by (-1)^(x+y) to centre the spectrum.
    P, Q = 2 * M, 2 * N
    fp = np.zeros((P, Q))
    fp[:M, :N] = I
    x, y = np.meshgrid(np.arange(P), np.arange(Q), indexing='ij')
    centre = np.where((x + y) % 2 == 0, 1.0, -1.0)
    F = fft2d(fp * centre)

    # 2. Power spectrum ----------------------------------------------------------
    spec_img = power_spectrum_image(F)
    save(args.spectrum_img, spec_img, 'power spectrum')

    # 3. Filter ------------------------------------------------------------------
    # Per the lecturer's clarification, -d is the cutoff radius D0 (in frequency
    # bins) of the step-3 filter, and also the step-9 kernel size.
    radius = args.spatial_filter
    H = make_filter(P, Q, args.filter_type, args.filter_mode, radius, args.order)
    names = {'L': 'low-pass', 'H': 'high-pass', 'I': 'Ideal', 'B': 'Butterworth', 'G': 'Gaussian'}
    extra = f", order n={args.order}" if args.filter_mode == 'B' else ''
    print(f"Filter: {names[args.filter_mode]} {names[args.filter_type]}, "
          f"radius D0={radius} bins (from -d), diameter D={2 * radius}{extra}, "
          f"spectrum {P}x{Q}")

    # 4. Filter image ------------------------------------------------------------
    filt_img = clip_uint8(H * 255.0)
    save(args.filter_img, filt_img, 'filter')

    # 5. Apply the filter --------------------------------------------------------
    IF = H * F

    # 6. Power spectrum of the filtered image ------------------------------------
    if_img = power_spectrum_image(IF)
    save(args.filtered_img, if_img, 'filtered spectrum')

    # 7. Back to the spatial domain ---------------------------------------------
    gp = np.real(ifft2d(IF)) * centre          # undo the centring
    J = gp[:M, :N]                             # crop the padding

    # 8. Final image -------------------------------------------------------------
    if args.filter_type == 'L':
        J_img = clip_uint8(J)
    else:
        # A high-pass result is zero-mean (DC removed) -> stretch for display
        J_img = to_uint8(J)
    save(args.final_img, J_img, 'final image J')

    # 9. Best spatial Gaussian (low-pass only) -----------------------------------
    G_img = None
    if args.filter_type == 'L':
        k = args.spatial_filter
        if k % 2 == 0:
            print(f"  note: even kernel size {k} has no centre pixel (half-pixel shift)")
        sigma, err = best_gaussian(I, J, k)
        kernel = gaussian_kernel_2d(k, sigma)
        G = convolve2d(I, kernel)
        G_img = clip_uint8(G)
        print(f"Best {k}x{k} spatial Gaussian: sigma = {sigma:.4f}, "
              f"MSE vs J = {err:.4f}, RMSE = {np.sqrt(err):.4f}")
        s_max = sigma_search_max(k)
        if sigma >= s_max * (1.0 - 1e-3):
            print(f"  WARNING: sigma reached the upper search limit ({s_max:g} = max(4*{k}, 1)). "
                  f"The {k}x{k} kernel is nearly uniform (box-like); the reported sigma is set "
                  f"by the search range, not a true optimum. The frequency filter blurs more "
                  f"than a {k}x{k} kernel can at this -d.")
        if args.filter_mode == 'G':
            # analytic reference: exp(-D^2/2D0^2) <-> spatial sigma = size / (2*pi*D0)
            D0 = float(radius)
            print(f"  (analytic sigma of the frequency Gaussian: rows {P / (2 * np.pi * D0):.4f}, "
                  f"cols {Q / (2 * np.pi * D0):.4f} - the kernel size truncates it)")
        np.set_printoptions(precision=4, suppress=True)
        print("  kernel:\n" + str(kernel))
        gauss_path = args.gauss_img
        if gauss_path is None and args.final_img:
            stem, ext = os.path.splitext(args.final_img)
            gauss_path = f"{stem}_gaussian{ext or '.png'}"
        save(gauss_path, G_img, 'spatial Gaussian result')
    else:
        print("Step 9 skipped (spatial Gaussian fit applies to low-pass filters only)")

    # Display --------------------------------------------------------------------
    if not args.no_display:
        import matplotlib.pyplot as plt
        panels = [(raw, 'Input image I'),
                  (spec_img, 'Power spectrum of I'),
                  (filt_img, f'Filter F ({names[args.filter_mode]} {names[args.filter_type]})'),
                  (if_img, 'Power spectrum of I_F'),
                  (J_img, 'Final image J (spatial)')]
        if G_img is not None:
            panels.append((G_img, f'I * Gaussian {args.spatial_filter}x{args.spatial_filter} '
                                  f'(sigma={sigma:.2f})'))
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        for ax in axes.ravel():
            ax.axis('off')
        for ax, (im, title) in zip(axes.ravel(), panels):
            ax.imshow(im, cmap='gray', vmin=0, vmax=255)
            ax.set_title(title)
        fig.tight_layout()
        plt.show()


if __name__ == '__main__':
    main()
