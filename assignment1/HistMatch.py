import argparse
import os
import sys

import cv2
import numpy as np

#number of gray levels in the images (8 bit)
L = 256  


#this function counts how many pixels each gray level has in the image (256 levels)
def compute_histogram(img):
    hist = np.zeros(L, dtype=np.int64)
    flat = img.ravel()
    for level in range(L):
        hist[level] = np.count_nonzero(flat == level)
    return hist

#this function devides every count by the total number of pixels
def normalize_histogram(hist):
    return hist / hist.sum()

#this function computes the cumulative distrivution function (CDF) of a histogram, which is the running sum of the normalized histogram
def compute_cdf(hist):
    p = normalize_histogram(hist)
    cdf = np.zeros(L, dtype=np.float64)
    running = 0.0
    for k in range(L):
        running += p[k]
        cdf[k] = running
    return cdf

#this futncion replaces pixel using a lookup tasblr
def apply_mapping(img, mapping):
    return mapping[img].astype(np.uint8)


#this function returns the running sums of the histogram counts as exact Python integers
#python ints are arbitrary precision, so this works for any image size without overflow
def _cumulative_counts(hist):
    running = 0
    cum = []
    for count in hist.tolist():
        running += int(count)
        cum.append(running)
    return cum


#this function builds the loopup table for equalizing one imahe
#scale the cumulative pixel count to a gray level and round using integers only.
#if the result is exactly halfway, choose the even value (76.5 becomes 76).
def equalization_mapping(hist):
    cum = _cumulative_counts(hist)
    total = cum[-1]
    scale = L - 1
    mapping = np.zeros(L, dtype=np.int64)
    for k in range(L):
        q, rem = divmod(scale * cum[k], total)
        #compare the remainder with total/2 (as 2*rem vs total, to stay in integers)
        if 2 * rem > total or (2 * rem == total and q % 2 == 1):
            q += 1
        mapping[k] = q
    return mapping


#this function runs the complete equalization operation: compites the originam histogram -> bbuilds the equalization mapping -> applies the mapping to the pixels -> computes the histogram of the resulting image
def equalize(img):
    mapping = equalization_mapping(compute_histogram(img))
    eq = apply_mapping(img, mapping)
    return eq, compute_histogram(eq), mapping


#this function builds a loopup table that maps each source gray kevek to a target gray level
#for every source level r, it finds the smallest target level z such that the CDF of the target at z is greater than or equal to the CDF of the source at r
#compare the source and target CDFs by cross-multiplying their pixel counts.
#python integers keep the comparison exact, even when the images have different sizes.
def matching_mapping(source_hist, target_hist):
    cum_s = _cumulative_counts(source_hist)
    cum_t = _cumulative_counts(target_hist)
    n_s, n_t = cum_s[-1], cum_t[-1]
    mapping = np.zeros(L, dtype=np.int64)
    z = 0
    for r in range(L):
        #find the smallest z such that cum_t[z]/n_t>=cum_s[r]/n_s
        while z < L - 1 and cum_t[z] * n_s < cum_s[r] * n_t:
            z += 1
        mapping[r] = z
    return mapping

#this function tuns the complete matching operation, it computes both histograms, builds the matching mapping, applies it to the source image and computes the histogram of the resulting image
def match_histograms(source, target):
    mapping = matching_mapping(compute_histogram(source), compute_histogram(target))
    matched = apply_mapping(source, mapping)
    return matched, compute_histogram(matched), mapping


#this function loads an image from disk, converts it to grayscale if needed, and rescales it to 0-255 if it is not 8-bit
def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error: cannot read image '{path}'", file=sys.stderr)
        sys.exit(1)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        # rescale 16-bit/float images to 0-255
        img = img.astype(np.float64)
        lo, hi = img.min(), img.max()
        img = np.zeros_like(img) if hi == lo else (img - lo) / (hi - lo) * 255
        img = np.round(img).astype(np.uint8)
    return img

#this function creates the distination directory if needed and writes the image
#is saving fails, it prints an error message and exits the program
def save_image(path, img):
    folder = os.path.dirname(path)
    try:
        if folder:
            os.makedirs(folder, exist_ok=True)
        ok = cv2.imwrite(path, img)
    except (cv2.error, OSError) as e:
        print(f"Error: cannot save '{path}': {e}", file=sys.stderr)
        sys.exit(1)
    if not ok:
        print(f"Error: cannot save '{path}' (unsupported extension?)", file=sys.stderr)
        sys.exit(1)


#this function draws one grayscale image in a matplotlib axis, with a title and no axes
def _show_image(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

#this fucntion draws a histogram in a matplotlib axis, with a title and a twin axis for the CDF
def _show_hist(ax, hist, title):
    ax.bar(np.arange(L), hist, width=1.0, color="0.25")
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_title(title)
    ax.set_xlabel("gray level")
    ax.set_ylabel("pixels")
    cdf_ax = ax.twinx()
    cdf_ax.plot(np.arange(L), compute_cdf(hist), color="tab:red", linewidth=1)
    cdf_ax.set_ylim(0, 1.05)
    cdf_ax.set_ylabel("CDF", color="tab:red")

#this fucntioon builds a complete figure with multiple rows, each containing an image and its histogram, and saves it to disk if a path is provided
def _figure(plt, title, rows, save_path=None):
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 3.6 * len(rows)),
                             gridspec_kw={"width_ratios": [1, 1.4]})
    axes = np.atleast_2d(axes)
    for (img, hist, name), (ax_img, ax_hist) in zip(rows, axes):
        _show_image(ax_img, img, name)
        _show_hist(ax_hist, hist, f"Histogram - {name}")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=110)
    return fig


#this function reads and validates the command line arguments, returning a namespace with the parsed values
def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Match the histogram of a source image to a target image "
                    "(grayscale, no OpenCV histogram functions).")
    p.add_argument("-s", "--source", required=True, help="source image")
    p.add_argument("-t", "--target", required=True, help="target image")
    p.add_argument("-o", "--output", default=None,
                   help="output folder for the result images and figures "
                        "(nothing is saved if omitted)")
    p.add_argument("--no-display", action="store_true",
                   help="do not open the display windows")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    #load rhe source and target images, convert to grayscale if needed, and rescale to 0-255 if not 8-bit
    source = load_gray(args.source)
    target = load_gray(args.target)
    print(f"source: {args.source}  {source.shape[1]}x{source.shape[0]}")
    print(f"target: {args.target}  {target.shape[1]}x{target.shape[0]}")

    h_source = compute_histogram(source)
    h_target = compute_histogram(target)

    #equalize the source and target images, and compute their histograms
    source_eq, h_source_eq, _ = equalize(source)
    target_eq, h_target_eq, _ = equalize(target)

    #match the source image to the target image, and compute the histogram of the matched image
    matched, h_matched, mapping = match_histograms(source, target)

    #define two functions to compute the L1 distance between histograms and the maximum absolute difference between CDFs
    def l1(a, b):
        return np.abs(normalize_histogram(a) - normalize_histogram(b)).sum()

    def cdf_err(a, b):
        return np.abs(compute_cdf(a) - compute_cdf(b)).max()

    print(f"source  mean={source.mean():6.2f} std={source.std():6.2f}")
    print(f"target  mean={target.mean():6.2f} std={target.std():6.2f}")
    print(f"matched mean={matched.mean():6.2f} std={matched.std():6.2f}")
    print(f"max |CDF difference| to target: source {cdf_err(h_source, h_target):.4f}"
          f" -> matched {cdf_err(h_matched, h_target):.4f}")
    print(f"L1 histogram distance to target: source {l1(h_source, h_target):.4f}"
          f" -> matched {l1(h_matched, h_target):.4f}")

    out = args.output
    if out:
        save_image(os.path.join(out, "source_gray.png"), source)
        save_image(os.path.join(out, "target_gray.png"), target)
        save_image(os.path.join(out, "source_equalized.png"), source_eq)
        save_image(os.path.join(out, "target_equalized.png"), target_eq)
        save_image(os.path.join(out, "matched.png"), matched)
        np.savetxt(os.path.join(out, "matching_mapping.txt"),
                   np.column_stack([np.arange(L), mapping]), fmt="%d",
                   header="r z  (source level -> matched level)")

    if args.no_display and not out:
        return 0

    import matplotlib
    if args.no_display:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_path = (lambda name: os.path.join(out, name)) if out else (lambda name: None)
    #the source and target images with their histograms
    _figure(plt, "1-2. Source and target images with their histograms",
            [(source, h_source, "Source"), (target, h_target, "Target")],
            fig_path("fig1_input_histograms.png"))
    #equalized source and target images with their histograms
    _figure(plt, "3. Equalized images and their histograms",
            [(source_eq, h_source_eq, "Source equalized"),
             (target_eq, h_target_eq, "Target equalized")],
            fig_path("fig2_equalized_histograms.png"))
    #matched source image and target image with their histograms
    _figure(plt, "4-5. Source matched to target, and the target with its histogram",
            [(matched, h_matched, "Source matched to target"),
             (target, h_target, "Target")],
            fig_path("fig3_matched_vs_target.png"))

    #plot the transfer functions: source equalization, target equalization, and the matching mapping
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(equalization_mapping(h_source), label="T(r): source equalization")
    ax.plot(equalization_mapping(h_target), label="G(z): target equalization")
    ax.plot(mapping, label="z = G⁻¹(T(r)): matching", linewidth=2)
    ax.plot([0, L - 1], [0, L - 1], "k:", linewidth=0.8, label="identity")
    ax.set_xlim(0, L - 1)
    ax.set_ylim(0, L - 1)
    ax.set_xlabel("input level")
    ax.set_ylabel("output level")
    ax.set_title("Transfer functions")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if out:
        fig.savefig(fig_path("fig4_transfer_functions.png"), dpi=110)

    if not args.no_display:
        plt.show()
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
