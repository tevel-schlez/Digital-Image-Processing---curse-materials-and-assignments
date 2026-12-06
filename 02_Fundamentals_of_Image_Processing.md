## 2. Fundamentals of image processing
*Source: Fundamentals(1).pdf, pp. 1–26; geometry on pp. 27–53 is developed in Chapter 7.*

### 2.1 Vision, acquisition and digitization
The retina has rods (sensitive to dim illumination) and cones (color perception in brighter conditions). Photopic and scotopic vision differ in sensitivity. The eye adapts over a large intensity range; perceived brightness is not simply proportional to measured intensity. The Weber ratio $\Delta I/I$ describes the relative intensity increment needed for discrimination. Identical gray patches can appear different against different backgrounds (p. 7).

A sensor measures energy from a scene. A grayscale image is a discrete function $f(x,y)$; a color image stores multiple components per pixel. **Sampling** discretizes coordinates; **quantization** discretizes amplitude. With $k$ bits per pixel there are $L=2^k$ levels, usually $0,\ldots,L-1$. An $M\times N$ grayscale image requires $MNk$ bits before headers and compression. An RGB image with 8 bits per channel requires 24 bits per pixel.

Spatial resolution controls the ability to distinguish nearby objects; intensity resolution controls the ability to distinguish nearby brightness levels. Insufficient spatial sampling causes aliasing. Insufficient intensity levels cause false contouring (p. 17). Saturation clips bright or dark values; noise introduces unwanted variation.

**Worked example:** 512×512 grayscale at 8 bits uses 262,144 bytes = 256 KiB. At 4 bits it uses 128 KiB, assuming packed storage. RGB at 8 bits/channel uses 768 KiB.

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
show(f[::8,::8], 'Spatial sampling: 32 x 32')
show(np.rint(f*3)/3, 'Quantization: 4 intensity levels')
```

### 2.2 Neighborhoods, connectivity and distance
For a pixel $p=(x,y)$, $N_4(p)$ contains the four horizontal/vertical neighbors; $N_D(p)$ contains four diagonals and $N_8=N_4\cup N_D$. Adjacency additionally requires pixels to satisfy a value criterion (e.g. both foreground). A path is a sequence of adjacent pixels. A connected component is a maximal connected set.

For $p=(x,y)$ and $q=(s,t)$:

$$D_E=\sqrt{(x-s)^2+(y-t)^2},\quad D_4=|x-s|+|y-t|,\quad D_8=\max(|x-s|,|y-t|).$$

For (1,2) and (4,6), the distances are 5, 7, and 4 respectively. Binary operations correspond to sets: OR = union, AND = intersection, NOT = complement, XOR = symmetric difference. Grayscale negative is $255-f$ for 8 bits. Convert unsigned integers to float or signed types before subtraction to avoid wraparound.

**Check:** Two foreground pixels touching only at a corner are connected under 8-connectivity but not under 4-connectivity.

```python
a=np.array([[1,0],[0,1]])
for connectivity in [1,2]:
    labels,count=ndi.label(a,structure=ndi.generate_binary_structure(2,connectivity))
    print('Connectivity',4 if connectivity==1 else 8,':',count,'components')
```

## Exam-style review

Original practice questions, not past exam questions.

1. A 1024×512 image has 16 possible intensities. What is its raw packed size?

### Answers

1. 4 bits/pixel × 524,288 pixels = 2,097,152 bits = 256 KiB.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
