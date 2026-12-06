## 3. Intensity transfer and spatial filtering
*Sources: IntensityTransform.pptx, slides 1–67; ImageRestoration.pdf, pp. 1–18.*

### 3.1 Point transformations
A point operation is $g(x,y)=T(f(x,y))$: output intensity depends on the corresponding input intensity only. A global histogram may determine $T$, but once fixed, the mapping is applied independently. A deterministic global mapping cannot create distinctions between equal input intensities.

| Operation | Formula | Effect |
|---|---|---|
| Negative | $s=L-1-r$ | invert bright/dark |
| Log | $s=c\log(1+r)$ | expand dark values, compress large values |
| Power law | $s=cr^\gamma$ | for normalized $r$, $\gamma<1$ brightens, $\gamma>1$ darkens |
| Contrast stretching | piecewise linear mapping | expand selected intensity interval |
| Threshold | $s=1$ if $r\ge t$, else 0 | create binary mask |

Gamma correction compensates for nonlinear display response: the slide 10 example uses display exponent 2.2 and correction exponent 1/2.2. Gray-level slicing emphasizes a selected band. Bit-plane slicing extracts bit $j$: $b_j=\lfloor r/2^j\rfloor\bmod2$. Higher bits generally carry larger intensity contributions.

**Worked example:** 8-bit negative of 70 is 185. For normalized input 0.25, gamma 0.5 gives 0.5; gamma 2 gives 0.0625.

### Python demonstration setup

Install dependencies with `pip install numpy scipy matplotlib opencv-python` if needed. Run this setup before the chapter examples, in order.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn
import cv2
rng = np.random.default_rng(42)
y,x = np.indices((256,256))
f = 0.15 + 0.35*x/255
f = np.where((x-80)**2+(y-80)**2<45**2, .85, f)
f[145:210,35:115] = .68
f[130:210,150:230] = .25 + .18*np.sin(x[130:210,150:230]*.8)
f = np.clip(f,0,1)
def show(a,title='',lo=0,hi=1):
    plt.figure(figsize=(4,4)); plt.imshow(a,cmap='gray',vmin=lo,vmax=hi); plt.title(title); plt.axis('off'); plt.show(); plt.close()
def u8(a): return np.rint(np.clip(a,0,1)*255).astype(np.uint8)
show(f,'Synthetic teaching image')
```

```python
for gamma in [.5,1,2]:
    t=np.linspace(0,1,256); plt.plot(t,t**gamma,label=f'gamma={gamma}')
plt.xlabel('Input'); plt.ylabel('Output'); plt.legend(); plt.show(); plt.close()
show(f**.5,'Gamma 0.5'); show(1-f,'Negative')
show((u8(f)>>7)&1,'Most significant bit')
```

### 3.2 Histogram equalization and matching
The histogram $h(r_k)=n_k$ counts pixels at intensity $r_k$. Normalize: $p(r_k)=n_k/(MN)$. The CDF is $C(k)=\sum_{j=0}^k p(r_j)$. Equalization uses
$$s_k=\operatorname{round}[(L-1)C(k)].$$
In the continuous model $T(r)=(L-1)\int_0^r p_r(w)dw$ produces a uniform density under the usual regularity conditions. Discrete equalization need not produce a uniform histogram: whole bins map together. This notebook uses the lecture's direct CDF formula rather than the alternative CDF-min normalization.

**Example:** counts [4,2,1,1] in a 2-bit image give CDF [0.5,0.75,0.875,1]. With nearest-integer rounding (half upward), the mapping is [2,2,3,3]; output counts [0,0,6,2].

Histogram matching specifies a desired distribution instead of uniformity. Compute source $T(r)$ and target $G(z)$ from their CDFs, then find $z\approx G^{-1}(T(r))$ by nearest target CDF value. Local histograms use moving windows and can improve contrast in regions that differ in illumination, but can amplify noise.

```python
im=u8(f); h=np.bincount(im.ravel(),minlength=256); lut=np.floor(255*np.cumsum(h)/im.size+.5).astype(np.uint8)
eq=lut[im]
show(eq/255,'CDF equalization')
plt.plot(h,label='Original'); plt.plot(np.bincount(eq.ravel(),minlength=256),label='Equalized'); plt.legend(); plt.show(); plt.close()
```

### 3.3 Spatial filters: correlation and convolution
A neighborhood operation uses a window around each pixel. Correlation multiplies the window by the mask as written; convolution reverses the mask in both dimensions.
$$g(x,y)=\sum_{s=-a}^a\sum_{t=-b}^b w(s,t)f(x-s,y-t).$$
For correlation use $f(x+s,y+t)$ instead. Symmetric masks give identical results. Padding choices (zero, replicate, reflect, periodic) affect borders. A normalized averaging filter has sum 1; a derivative filter has sum 0 and therefore responds zero to constant regions away from boundaries.

- Box filter: all weights $1/(mn)$; reduces random noise but blurs edges.
- Gaussian: $G(x,y)=\frac{1}{2\pi\sigma^2}e^{-(x^2+y^2)/(2\sigma^2)}$; discrete weights should be normalized. Larger $\sigma$ gives stronger smoothing. A Gaussian is separable.
- Median: nonlinear order-statistic filter; useful for impulse noise and preserves many edges better than a mean filter.
- First derivatives: gradient $\nabla f=(G_x,G_y)$, magnitude $\sqrt{G_x^2+G_y^2}$, direction $\operatorname{atan2}(G_y,G_x)$. Direction is normal to the edge.
- Sobel correlation masks: $G_x=[[-1,0,1],[-2,0,2],[-1,0,1]]$, $G_y=G_x^T$ (row coordinates increase downward).
- Laplacian: $\nabla^2 f=f_{xx}+f_{yy}$; discrete four-neighbor mask has center −4 and adjacent +1. For this convention sharpening uses $f-\alpha\nabla^2 f$. Second derivatives react strongly to noise.

**Example:** a 3×3 neighborhood with eight values 10 and one 250 has mean 36.67 and median 10. A derivative at a step edge is a peak; a second derivative changes sign near the edge.

```python
noisy=f.copy(); r=rng.random(f.shape); noisy[r<.035]=0; noisy[r>.965]=1
show(noisy,'Salt and pepper noise'); show(ndi.uniform_filter(noisy,3),'Mean filter'); show(ndi.median_filter(noisy,3),'Median filter')
mag=np.hypot(ndi.sobel(f,axis=0),ndi.sobel(f,axis=1)); show(mag,'Sobel magnitude',0,mag.max())
```

### 3.4 Restoration and noise models
The restoration lecture begins with additive noise $g=f+\eta$; a more general linear shift-invariant degradation is $g=h*f+\eta$. Noise distributions shown include Gaussian, Rayleigh, gamma, exponential, uniform and impulse. Periodic interference creates localized spectral peaks (see Chapter 5).

For a window of $n$ samples $z_i$, arithmetic mean is $\sum z_i/n$, geometric mean is $(\prod z_i)^{1/n}$, harmonic mean is $n/\sum 1/z_i$, and contra-harmonic mean is $\sum z_i^{Q+1}/\sum z_i^Q$. Handle zero values carefully. Positive Q reduces pepper noise, negative Q reduces salt noise; the wrong sign can amplify corruption (pp. 10–11). Max filter removes dark impulses; min filter removes bright impulses. Alpha-trimmed mean removes equal numbers of smallest and largest values then averages the remainder. Adaptive filters use local statistics; flat regions can be smoothed more than detailed regions.

**Check:** Which filter is appropriate for mixed salt-and-pepper noise? Median. Why not simply increase the Gaussian kernel? It will blur fine structures and is sensitive to large impulses.

## Exam-style review

Original practice questions, not past exam questions.

1. Why can equalization fail to produce a uniform discrete histogram?
2. What is the difference between convolution and correlation? When do they agree?
3. For salt-and-pepper noise, compare Gaussian and median filtering.

### Answers

1. Discrete bins cannot be split by a deterministic global lookup table; rounding merges levels.
2. Convolution flips the kernel; correlation does not. Symmetric masks agree with identical padding.
3. Median rejects isolated extreme values; Gaussian spreads their effect and blurs structure.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
