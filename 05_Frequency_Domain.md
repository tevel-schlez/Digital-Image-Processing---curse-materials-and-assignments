## 5. Frequency domain — מרחב התדר
*Sources: FourierTransform.pdf, pp. 1–97; ImageRestoration.pdf, pp. 7,19–21; ImagePyramids.pdf.*

### 5.1 From waves to Fourier representation
A sinusoid $A\cos(2\pi ux+\phi)$ has amplitude A, frequency u, phase $\phi$. A Fourier series represents periodic functions as sums of harmonics; the Fourier transform generalizes frequency representation. A step has a jump; a rectangular pulse has finite support; the Dirac impulse has unit integral and samples a function by $\int f(t)\delta(t-t_0)dt=f(t_0)$. Euler's formula $e^{j\theta}=\cos\theta+j\sin\theta$ connects sinusoidal and complex representations.
$$F(u)=\int_{-\infty}^{\infty}f(x)e^{-j2\pi ux}dx,\quad f(x)=\int_{-\infty}^{\infty}F(u)e^{j2\pi ux}du.$$
A rectangular pulse of amplitude A and width W centered at zero transforms to $AW\,\mathrm{sinc}(uW)$ with $\mathrm{sinc}(t)=\sin(\pi t)/(\pi t)$. Narrow spatial support implies broader spectral support. The Gaussian transforms into a Gaussian. The impulse transforms to a constant (if centered at zero).

For an $M\times N$ image, using row/column indices $x,y$ consistently:
$$F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1}f(x,y)e^{-j2\pi(ux/M+vy/N)}$$
$$f(x,y)=\frac1{MN}\sum_{u=0}^{M-1}\sum_{v=0}^{N-1}F(u,v)e^{j2\pi(ux/M+vy/N)}.$$
Magnitude $|F|=\sqrt{\Re(F)^2+\Im(F)^2}$, phase $\phi=\operatorname{atan2}(\Im F,\Re F)$, power $|F|^2$. DC $F(0,0)=MN\bar f$. Low frequencies encode slowly varying structure; high frequencies encode sharp changes, fine texture and often noise. Phase is crucial for spatial arrangement. Plot $\log(1+|F|)$ because of large dynamic range. Shift DC to the center for visualization.

**Example:** constant 4×4 image of intensity 10 gives DC=160 and all other DFT coefficients zero. A real-valued cosine aligned with a DFT bin gives two conjugate peaks.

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
F=np.fft.fftshift(np.fft.fft2(f)); spec=np.log1p(abs(F))
show(spec,'Centered log Fourier magnitude',0,spec.max())
wave=np.cos(2*np.pi*8*x/256); S=np.log1p(abs(np.fft.fftshift(np.fft.fft2(wave))))
show(wave,'8 cycles across columns',-1,1); show(S,'Two spectral peaks',0,S.max())
assert np.allclose(np.fft.ifft2(np.fft.ifftshift(F)).real,f)
```

### 5.2 Fourier properties and filtering
DFT is periodic in both frequency indices and separable into successive 1D transforms. Real inputs have conjugate symmetry $F(-u,-v)=F(u,v)^*$ (indices modulo dimensions). Translating the image changes phase but not magnitude for circular shifts. Rotation rotates the spectrum. Linearity allows sums to be transformed term by term.

Convolution theorem: $\mathcal F\{f*h\}=FH$; correlation corresponds to a product with a conjugate under the matching convention. DFT multiplication produces circular convolution; zero-pad to at least $M+P-1$ by $N+Q-1$ for linear convolution with a $P\times Q$ kernel, then crop appropriately. The Fourier lecture pp. 49–54 compares spatial and frequency filtering and explains the processing scheme.

Let $D$ be distance from centered DC, $D_0$ cutoff, n filter order.

| Low-pass filter | Transfer function |
|---|---|
| Ideal | $H=1$ for $D\le D_0$, 0 otherwise |
| Butterworth | $H=1/[1+(D/D_0)^{2n}]$ |
| Gaussian | $H=e^{-D^2/(2D_0^2)}$ |

High-pass counterpart $H_{HP}=1-H_{LP}$. Ideal cutoff causes ringing due to abrupt discontinuity; Gaussian has a smooth response, Butterworth offers adjustable transition. High-frequency emphasis combines original and high-pass response, preserving some DC. Band-reject filters suppress a frequency range; notch filters target specific peaks (use conjugate pairs for real images).

Filtering workflow: pad if needed → transform → center if using centered mask → multiply $G=HF$ → undo shift → inverse transform → crop and take real part (small imaginary roundoff). Do not take absolute value of signed high-pass results unless explicitly visualizing magnitude.

```python
D=np.hypot(y-128,x-128); D0=15
for name,H in [('Ideal',D<=D0),('Butterworth',1/(1+(D/D0)**4)),('Gaussian',np.exp(-D**2/(2*D0**2)))]:
    out=np.fft.ifft2(np.fft.ifftshift(F*H)).real; show(out,name+' low pass (circular)')
H=1-np.exp(-D**2/(2*D0**2)); hp=np.fft.ifft2(np.fft.ifftshift(F*H)).real
show(hp,'Signed high pass',-.4,.4)
```

### 5.3 Sampling, aliasing and FFT
Sampling a continuous signal by an impulse train creates periodic copies of its spectrum spaced by sampling frequency $f_s=1/\Delta T$. For a bandlimited signal with maximum frequency $f_{max}$, the lecture gives $f_s>2f_{max}$ to separate copies and reconstruct by low-pass filtering. Under-sampling overlaps replicas, producing aliasing; anti-aliasing low-pass filtering precedes downsampling. In 2D the condition applies along each sampled direction for a rectangular frequency support.

Direct 1D DFT costs $O(N^2)$; radix-2 FFT splits even and odd samples, recursively transforms and combines with complex twiddle factors for $O(N\log N)$. Separable 2D FFT costs $O(MN(\log M+\log N))$. FFT is an algorithm to compute the DFT, not a different transform.

```python
t=np.arange(0,1,1/16); dense=np.linspace(0,1,1000)
plt.plot(dense,np.cos(2*np.pi*12*dense),label='12 Hz'); plt.plot(dense,np.cos(2*np.pi*4*dense),label='4 Hz alias'); plt.scatter(t,np.cos(2*np.pi*12*t),label='16 Hz samples'); plt.legend(); plt.show(); plt.close()
```

### 5.4 Frequency-domain restoration
For $G=HF+N$, inverse filtering estimates $\hat F=G/H$. Small or zero $H$ makes this unstable; motion blur can produce such zeros. A restricted inverse filter avoids frequencies where division is unreliable. The Wiener-style estimate (standard formulation of the signal-to-noise restoration idea in the final restoration slides) is
$$\hat F=\frac{H^*}{|H|^2+S_N/S_F}G.$$
This trades deblurring against noise amplification. If noise is periodic, inspect the spectrum and suppress isolated conjugate peaks. A notch may remove actual image content at the same frequency, so rejection should be selective.

```python
periodic=f+.12*np.cos(2*np.pi*24*x/256)
P=np.fft.fftshift(np.fft.fft2(periodic)); notch=(np.hypot(y-128,x-104)>1)&(np.hypot(y-128,x-152)>1)
show(periodic,'Periodic interference'); show(np.fft.ifft2(np.fft.ifftshift(P*notch)).real,'Notch restoration')
```

### 5.5 Multiresolution and pyramids
ImagePyramids.pdf pp. 2–8 illustrates a hierarchy of approximations and prediction residuals. A Gaussian pyramid smooths and downsamples, usually by two along each dimension: $G_{i+1}=\downarrow_2(h*G_i)$. A Laplacian pyramid stores $L_i=G_i-\operatorname{expand}(G_{i+1})$ and the coarsest Gaussian level. Reconstruct by expanding and adding residuals recursively. A Difference of Gaussians (DoG) subtracts two Gaussian-smoothed images at the same spatial resolution; it is related to but not identical to the downsampled Laplacian pyramid.

Blending (pp. 11–12): build Laplacian pyramids for both images, blend corresponding levels with spatially varying weights, and reconstruct. Coarse levels blend gradually while fine details remain local. This avoids an obvious seam compared with direct concatenation.

```python
G=[f.astype(np.float32)]
for i in range(3): G.append(cv2.pyrDown(G[-1]))
L=[G[i]-cv2.pyrUp(G[i+1],dstsize=(G[i].shape[1],G[i].shape[0])) for i in range(3)]
rec=G[-1]
for i in reversed(range(3)): rec=cv2.pyrUp(rec,dstsize=(G[i].shape[1],G[i].shape[0]))+L[i]
print('Reconstruction max error:',np.max(abs(rec-G[0])))
for i,a in enumerate(G): show(a,f'Gaussian level {i}: {a.shape}')
show(L[0],'Laplacian detail',-.4,.4)
```

## Exam-style review

Original practice questions, not past exam questions.

1. An image has mean 50 and 100×100 pixels. What is its DC coefficient?
2. Why must we pad before FFT-based linear convolution? What size is sufficient for 100×100 and 5×5?
3. A signal contains frequencies up to 30 Hz. Is sampling at 40 Hz sufficient?

### Answers

1. 500,000.
2. Avoid circular wraparound; at least 104×104.
3. No; require more than 60 Hz under lecture condition.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
