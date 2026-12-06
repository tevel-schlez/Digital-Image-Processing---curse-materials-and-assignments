## 7. Image geometry
*Sources: Fundamentals(1).pdf pp. 27–53; SpaceSubdivision.pdf; SIFT.pdf; ImagePyramids.pdf.*

### 7.1 Geometric transformations and interpolation
A geometric operation changes coordinates, unlike intensity transfer. For column vectors $p=[x,y,1]^T$, homogeneous matrices make composition possible:
$$T=\begin{bmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{bmatrix},\quad R=\begin{bmatrix}\cos\theta&-\sin\theta&0\\\sin\theta&\cos\theta&0\\0&0&1\end{bmatrix},\quad S=\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&1\end{bmatrix}.$$
Horizontal shear $x'=x+ky$ has upper-right 2D off-diagonal k; vertical shear $y'=y+kx$ has lower-left k. Rotate around center c using $T(c)RT(-c)$. Compose $T_2T_1p$ to apply $T_1$ first. Order matters. Coordinates in image arrays are indexed [row,column], whereas geometric points are (x,y)=(column,row); y increases downward in common image libraries.

Forward mapping sends input pixels into output, causing holes or collisions after rounding. Backward mapping visits each output pixel, computes inverse position and interpolates. Nearest neighbor copies closest sample; bilinear interpolates four neighbors. For fractional offsets $a,b$ between corners:
$$v=(1-a)(1-b)v_{00}+a(1-b)v_{10}+(1-a)bv_{01}+abv_{11}.$$
Quadratic/cubic interpolation use larger neighborhoods and polynomial models (Fundamentals pp. 48–53); bicubic commonly uses 4×4 samples and can overshoot. Nearest is fast and useful for categorical masks; bilinear is smoother; cubic often retains more detail but costs more. Downsampling needs anti-aliasing.

**Worked example:** corners top-left 10, top-right 30, bottom-left 50, bottom-right 70 at a=.25,b=.5 yield 35. Translation (2,3) followed by scaling (2,2) sends (1,1) to (6,8); reverse order sends it to (4,5).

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
M=cv2.getRotationMatrix2D((128,128),30,.8)
for name,method in [('Nearest',cv2.INTER_NEAREST),('Bilinear',cv2.INTER_LINEAR),('Bicubic',cv2.INTER_CUBIC)]:
    out=cv2.warpAffine(f.astype(np.float32),M,(256,256),flags=method); show(out,name)
```

### 7.2 Space subdivision and geometric search
SpaceSubdivision.pdf pp. 2–10 compares structures for proximity and region queries.

| Structure | Partition | Trade-off |
|---|---|---|
| Uniform grid | fixed cells | easy indexing; empty/dense cells, resolution choice |
| Quadtree | four equal children recursively in 2D | adapts to density; neighbor traversal may go up/down tree |
| Octree | eight children in 3D | useful for 3D graphics |
| k-d tree | binary axis-aligned split | efficient point queries when partition is suitable |
| BSP tree | arbitrary-direction line/plane split | flexible geometry; more complex construction |
| Voronoi diagram | region closest to each seed | explicit nearest-seed regions |

A quadtree can stop when the number of items is below a threshold or a minimum size is reached. A k-d tree searches likely branches and prunes cells whose distance bound exceeds the best candidate. In high dimensions or unfavorable distributions, search can degrade. Voronoi boundaries consist of points equidistant from neighboring seeds.

```python
from scipy.spatial import KDTree
points=rng.uniform(0,1,(12,2)); tree=KDTree(points); query=[.5,.5]; dist,idx=tree.query(query)
xx,yy=np.meshgrid(np.linspace(0,1,200),np.linspace(0,1,200)); _,regions=tree.query(np.c_[xx.ravel(),yy.ravel()])
plt.imshow(regions.reshape(xx.shape),extent=(0,1,0,1),origin='lower',alpha=.35); plt.scatter(*points.T); plt.scatter(*query,marker='x'); plt.plot([query[0],points[idx,0]],[query[1],points[idx,1]]); plt.title('Nearest seed regions and query'); plt.show(); plt.close()
```

### 7.3 SIFT — Scale Invariant Feature Transform
*SIFT.pdf pp. 3–27, matching and Hough examples pp. 30–37.*

Goal: identify repeatable local features for correspondence between images with scale, rotation and illumination changes (robustness to viewpoint is limited, not absolute invariance).

1. Construct Gaussian scale space $L(x,y,\sigma)=G(x,y,\sigma)*I(x,y)$ with multiple scales per octave; downsample for next octave.
2. Compute $D(x,y,\sigma)=L(x,y,k\sigma)-L(x,y,\sigma)\approx(k-1)\sigma^2\nabla^2 L$. DoG approximates scale-normalized LoG efficiently.
3. Detect extrema in 3D scale space by comparing a candidate to 26 neighbors (8 at same scale, 9 above, 9 below).
4. Refine location using a local quadratic Taylor expansion. With offset vector $\Delta$, derivative d and Hessian H, $\hat\Delta=-H^{-1}d$. Reject low-contrast responses. Reject unstable edge responses using the spatial Hessian ratio $\operatorname{Tr}(H)^2/\det H$ (positive determinant required); if principal curvature ratio exceeds r, the threshold is $(r+1)^2/r$.
5. Assign dominant orientation from a Gaussian-weighted local gradient orientation histogram (36 bins in the conventional SIFT method). Significant secondary peaks can yield additional orientations.
6. Build descriptor relative to keypoint orientation and scale: typically 4×4 spatial cells × 8 orientation bins = 128 values. Normalize, clip large values and renormalize to reduce illumination sensitivity.
7. Match descriptors by nearest-neighbor distance; ratio of best to second-best distance rejects ambiguous matches. Geometric consistency or Hough-style voting can group matches by common object pose.

A keypoint is a location, scale and orientation; a descriptor is a vector describing the local appearance. A strong edge is not necessarily a good keypoint because position along that edge is ambiguous. The pyramid supplies scale robustness, orientation assignment supplies rotation robustness and descriptor normalization supplies some photometric robustness.

```python
# Add repeatable texture for a more useful feature-matching demonstration.
base=u8(f).copy()
for i in range(45):
    px,py=rng.integers(15,240,2); cv2.circle(base,(int(px),int(py)),int(rng.integers(2,7)),int(rng.integers(0,256)),-1)
trans=cv2.warpAffine(base,cv2.getRotationMatrix2D((128,128),25,.8),(256,256))
sift=cv2.SIFT_create(); k1,d1=sift.detectAndCompute(base,None); k2,d2=sift.detectAndCompute(trans,None)
matches=cv2.BFMatcher().knnMatch(d1,d2,k=2); good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.75*pair[1].distance]
print('Keypoints:',len(k1),len(k2),'ratio-test matches:',len(good))
vis=cv2.drawMatches(base,k1,trans,k2,good[:25],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
plt.figure(figsize=(9,4)); plt.imshow(cv2.cvtColor(vis,cv2.COLOR_BGR2RGB)); plt.axis('off'); plt.show(); plt.close()
```

## Exam-style review

Original practice questions, not past exam questions.

1. Why is backward mapping useful? Compute bilinear interpolation of corners 0,20,40,60 at the midpoint.
2. Which SIFT steps address scale and rotation? Why reject edge-like extrema?
3. Compare a uniform grid and quadtree for clustered points.

### Answers

1. Every output pixel is visited; midpoint value is (0+20+40+60)/4=30.
2. Gaussian scale-space extrema and dominant orientation respectively; edge localization along the edge is unstable.
3. Grid has fixed cells and may waste space; quadtree refines dense regions but requires tree traversal.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
