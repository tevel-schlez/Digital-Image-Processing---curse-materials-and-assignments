## 4. Object boundary
*Sources: canny.pdf; Boundary and Hough Transform.pdf; Boundary_Representation.pdf; MorphologicalProcessing.pdf.*

### 4.1 Edge detection versus boundaries
An edge is a local intensity discontinuity; an object boundary is an organized contour. Texture and noise cause spurious edges; shadows and weak contrast create gaps. The elephant example in Boundary and Hough Transform pp. 1–4 illustrates why gradient maps do not directly reproduce human-marked contours.

**Canny algorithm (canny.pdf pp. 1–10):**
1. Gaussian smoothing balances noise suppression and localization.
2. Estimate partial derivatives, magnitude and orientation (the lecture uses 2×2 masks; many implementations use Sobel).
3. Non-maximum suppression: compare magnitude with neighbors along the gradient direction (often quantized to 0°,45°,90°,135°); keep local ridge peaks to thin edges.
4. Double threshold: strong edges above $T_H$, weak edges between $T_L$ and $T_H$, discard below $T_L$. Hysteresis retains weak pixels connected to strong contours. The slides illustrate $T_H=2T_L$; this is an example, not a universal requirement.

A high threshold reduces false positives but loses edges. A low threshold admits noise. Hysteresis uses both evidence and connectivity. A thin line can be viewed as two opposite-polarity edges; the final Canny slide describes detecting lines directly from the smoothed response without the derivative step.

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
g=cv2.GaussianBlur(u8(f),(5,5),1)
for low,high in [(20,40),(80,160)]:
    show(cv2.Canny(g,low,high)/255,f'Canny {low}/{high}')
```

### 4.2 Morphology
A binary foreground is a set $A$; a structuring element $B$ specifies shape, size and origin. Translation $B_z$ shifts it; reflection $\hat B$ negates its coordinates.

$$A\ominus B=\{z:B_z\subseteq A\},\qquad A\oplus B=\{z:(\hat B)_z\cap A\ne\varnothing\}.$$
Erosion keeps positions where the entire element fits; dilation grows the foreground where the reflected element overlaps. With a centered symmetric element, erosion behaves like local AND, dilation like OR.

$$A\circ B=(A\ominus B)\oplus B,\qquad A\bullet B=(A\oplus B)\ominus B.$$
Opening removes small foreground structures and narrow connections; closing fills small gaps and holes. They are idempotent under standard set definitions, but are not inverses. Boundary extraction: $\beta(A)=A-(A\ominus B)$. Hit-or-miss detects a prescribed foreground/background pattern via $(A\ominus B_1)\cap(A^c\ominus B_2)$. Hole filling starts from a seed inside the hole and iterates $X_k=(X_{k-1}\oplus B)\cap A^c$ until stable, then unions with $A$.

The lecture pp. 15–24 illustrates opening as rolling the structuring element inside the object and closing outside it. Morphological filtering can prepare an edge map for tracing.

```python
mask=f>.6; mask[60:65,70:75]=False; mask[10,10]=True
se=np.ones((3,3),bool)
for name,a in [('Input',mask),('Erosion',ndi.binary_erosion(mask,se)),('Dilation',ndi.binary_dilation(mask,se)),('Opening',ndi.binary_opening(mask,se)),('Closing',ndi.binary_closing(mask,se)),('Boundary',mask & ~ndi.binary_erosion(mask,se))]: show(a,name)
```

### 4.3 Boundary tracking and representation
Boundary and Hough Transform pp. 8–10: preprocessing uses shrink/expand and thinning; an approximate boundary may be refined by searching along normals for strong edges and fitting a curve. Divide-and-conquer connects endpoints, searches the perpendicular bisector for a strong edge, splits at that point and repeats.

Boundary_Representation.pdf pp. 3–9: 4-connectivity avoids diagonal shortcuts, 8-connectivity preserves diagonal contours, and m-connectivity permits a diagonal link only if the common 4-neighbors contain no foreground pixel. Moore-neighbor tracing chooses a seed, searches the 8-neighborhood in a consistent circular order, moves and updates search state; closure should depend on state recurrence rather than merely revisiting a pixel. Branches and open contours need explicit handling.

Freeman chain code stores successive directions. This lecture uses **0=E, 1=SE, 2=S, 3=SW, 4=W, 5=NW, 6=N, 7=NE**. Its representation depends on starting point and rotation. Polygonal approximation stores vertices instead of every pixel. Ramer–Douglas–Peucker recursively splits at the point with largest deviation if it exceeds tolerance. Larger tolerance gives fewer vertices but greater error. Chain code preserves the pixel path; polygon is a compact geometric approximation.

```python
contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
contour=max(contours,key=cv2.contourArea)
for eps in [1,5,15]:
    poly=cv2.approxPolyDP(contour,eps,True); print('Tolerance',eps,'vertices',len(poly))
    p=poly[:,0,:]; p=np.vstack([p,p[0]]); plt.plot(p[:,0],p[:,1],label=str(eps))
plt.gca().invert_yaxis(); plt.axis('equal'); plt.legend(); plt.show(); plt.close()
```

### 4.4 Fitting and Hough transform
Least squares fits $y=mx+c$ by minimizing $\sum_i(y_i-mx_i-c)^2/N$. Solving the normal equations gives
$$m=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},\quad c=\bar y-m\bar x.$$
Vertical lines are problematic. Normal parameterization allows every orientation; this notebook uses $\rho=x\cos\theta+y\sin\theta$ with signed $\rho$ and $0\le\theta<\pi$. The Hough lecture p. 21 instead uses $\rho=-x\cos\theta+y\sin\theta$, nonnegative $\rho$ and a full angular range; both can represent lines when used consistently. Orthogonal fitting minimizes squared perpendicular distances. Polynomial fitting is linear in the polynomial coefficients even if the curve is nonlinear in x.

**Hough transform:** each edge point votes for all compatible line parameters; its votes trace a sinusoid in parameter space. Collinear points vote for the same bin. Peaks identify candidate lines even if disconnected. Quantization controls precision, memory and noise sensitivity. Noise spreads votes; clutter produces false peaks. Circle detection uses $(x-a)^2+(y-b)^2=r^2$; fixed radius gives a 2D center accumulator; unknown radius adds a dimension. Gradient direction restricts possible centers.

**Worked example:** points (3,1),(3,2),(3,5) share $\theta=0,\rho=3$ in our convention. Hough finds a vertical line without infinite slope.

```python
pts=np.array([[3,1],[3,2],[3,5],[1,4]])
th=np.linspace(0,np.pi,181,endpoint=False)
for px,py in pts: plt.plot(th*180/np.pi,px*np.cos(th)+py*np.sin(th),label=f'({px},{py})')
plt.xlabel('theta (degrees)'); plt.ylabel('rho'); plt.legend(); plt.show(); plt.close()
```

## Exam-style review

Original practice questions, not past exam questions.

1. Why does Canny perform non-maximum suppression before thresholding?
2. Which morphology operation closes narrow breaks? Which extracts an internal boundary?
3. For the line x=7, give a Hough parameter pair in the notebook convention.

### Answers

1. To retain local peaks across ridges and make thin edges before strong/weak classification.
2. Closing; internal boundary is foreground minus its erosion.
3. $\theta=0,\rho=7$.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
