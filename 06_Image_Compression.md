## 6. Image compression
*Sources: ImageCompression.pdf pp. 1–67; JPEG.ppt; Video Compression H.264.pdf pp. 1–65.*

### 6.1 Redundancy and quality
Compression reduces the data needed to represent information. Coding redundancy uses unnecessarily long symbols; spatial/temporal redundancy arises from correlation; irrelevant information is detail that can be discarded for the task. Lossless coding reconstructs exactly; lossy coding accepts distortion.
$$C=b/b',\quad R=1-1/C,\quad L_{avg}=\sum_k p_k l_k,\quad H=-\sum_k p_k\log_2 p_k.$$
Entropy measures uncertainty in bits/symbol, with $0\log 0=0$. For a memoryless source it bounds average uniquely decodable code length. For probabilities [0.5,0.25,0.25], H=1.5 bits; a prefix code 0,10,11 attains this value. If 8000 bits compress to 2000 bits, C=4 and R=75%.

Fidelity can be measured numerically or by human rating. Standard numerical definitions:
$$MSE=\frac1{MN}\sum(f-\hat f)^2,\quad RMSE=\sqrt{MSE},\quad PSNR=10\log_{10}\frac{(L-1)^2}{MSE}.$$
The compression slides pp. 8–9 appear to interchange subjective/objective labels and omit factors in RMS; here numerical measures are objective and human ratings subjective. PSNR is an additional standard study metric; identical images have infinite PSNR. The slides also show mean-square SNR using reconstructed signal energy divided by error energy.

### 6.2 Coding algorithms
- **Huffman:** repeatedly merge the two least probable nodes, then label branches 0/1. A prefix-free code permits unambiguous decoding. Ties may yield different valid trees.
- **Golomb:** for nonnegative integer n and parameter m, encode quotient $q=\lfloor n/m\rfloor$ in unary (q ones then zero in our convention), remainder $r=n\bmod m$ in truncated binary. With $m=2^k$ this is Rice coding with k remainder bits. Useful for geometrically distributed values.
- **Arithmetic:** start with interval [0,1); subdivide by symbol probabilities and recursively select the subinterval. Any sufficiently precise tag in the final interval represents the sequence, provided length or EOF is known. Adaptive contexts update probabilities consistently at encoder and decoder.
- **LZW:** start with a shared dictionary of symbols, output the longest matching phrase, add phrase+next symbol, continue. Decoder rebuilds the same dictionary; no separate phrase dictionary need be transmitted.
- **Run length:** store repeated values and counts, e.g. AAAABB → (A,4),(B,2); useful for long uniform runs, can expand random data. Binary images can store alternating run lengths or changing-element positions.
- **Symbol-based coding:** represent recurring shapes by dictionary symbols and positions; exactness depends on matching method.
- **Bit-plane coding:** split pixel values into binary planes, then encode each plane.
- **Quadtree:** recursively subdivide until a region is uniform or meets an error criterion. Uniform-region coding can be lossless; approximate representative values are lossy.

**Arithmetic example:** A has p=.75 and B=.25. A maps to [0,.75); AB maps to [.5625,.75). A tag .625 lies in that interval. **Golomb example:** n=13,m=4 → q=3,r=1 → 1110 01 under the stated unary convention.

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
from collections import Counter
import heapq,itertools
symbols='AAAAAAAABBBBCCDD'; counter=Counter(symbols); serial=itertools.count()
heap=[(v,next(serial),k) for k,v in counter.items()]; heapq.heapify(heap)
while len(heap)>1:
    p,_,a=heapq.heappop(heap); q,_,bb=heapq.heappop(heap); heapq.heappush(heap,(p+q,next(serial),(a,bb)))
def codes(tree,prefix=''):
    if isinstance(tree,str): return {tree:prefix or '0'}
    return codes(tree[0],prefix+'0')|codes(tree[1],prefix+'1')
code=codes(heap[0][2]); p=np.array(list(counter.values()))/len(symbols)
print(code,'Entropy:',-np.sum(p*np.log2(p)),'Average bits:',sum(counter[k]*len(v) for k,v in code.items())/len(symbols))
```

### 6.3 Transform and predictive coding; JPEG
Transform coding changes representation so energy is concentrated in fewer coefficients. Predictive coding instead predicts a sample from already available neighbors and encodes residual $e=x-\hat x_p$; the decoder computes the same prediction and adds residual. Quantizing residuals makes it lossy and requires consistent reconstructed references.

Baseline JPEG lecture sequence: optional RGB → YCbCr; possible chroma subsampling; split components into 8×8 blocks; level shift by 128 for 8-bit samples; DCT; quantize; zigzag; differential DC coding and run-length AC coding; entropy coding (typically Huffman). Y describes luma, Cb/Cr color differences; lower chroma resolution exploits visual sensitivity. The lecture's color coefficients are rounded approximations, not an exact reversible integer transform. Its grayscale size statement is ambiguous: raw 8-bit grayscale is one third the size of 24-bit RGB at equal resolution, not 75% of it.

Orthonormal 2D DCT for an 8×8 block $a$:
$$C(u,v)=\alpha(u)\alpha(v)\sum_{x,y=0}^{7}a(x,y)\cos\frac{(2x+1)u\pi}{16}\cos\frac{(2y+1)v\pi}{16},$$
where $\alpha(0)=1/\sqrt8$ and $\alpha(k)=1/2$ otherwise. DC is 8 times the block mean after level shift. AC represents varying cosine patterns. Quantization $K(u,v)=\operatorname{round}(C(u,v)/Q(u,v))$ is the main irreversible step; dequantization multiplies K by Q but does not restore discarded precision. Larger Q usually gives smaller files and worse fidelity. Zigzag tends to group high-frequency zeros. Entropy coding itself is lossless. The decoder reverses the sequence (inverse DCT after dequantization). Block artifacts emerge at strong quantization.

**Worked example:** constant block with pixel value 140 becomes 12 after subtracting 128; DC=96, all AC=0. With Q(0,0)=16, quantized DC=6 and reconstruction is exact for this special block.

```python
block=u8(f)[40:48,40:48].astype(float)-128
C=dctn(block,norm='ortho'); Q=12+4*np.add.outer(np.arange(8),np.arange(8)); K=np.rint(C/Q)
rec=idctn(K*Q,norm='ortho')+128
print('Nonzero quantized coefficients:',np.count_nonzero(K),'of 64')
print('Block RMSE:',np.sqrt(np.mean((block+128-rec)**2)))
for quality in [90,30,5]:
    ok,buf=cv2.imencode('.jpg',u8(f),[cv2.IMWRITE_JPEG_QUALITY,quality]); assert ok
    dec=cv2.imdecode(buf,cv2.IMREAD_GRAYSCALE); mse=np.mean((dec.astype(float)-u8(f))**2)
    print('Quality',quality,'bytes',len(buf),'PSNR',10*np.log10(255**2/mse)); show(dec/255,f'JPEG quality {quality}')
```

### 6.4 Video and H.264/AVC
Video is a sequence of frames. For 640×480 RGB at 30 fps, raw throughput is 27,648,000 bytes/s (~27.65 MB/s). A codec balances quality, bitrate, speed and complexity. Video exploits spatial and temporal redundancy.

**Intra prediction** predicts from already reconstructed neighbors within a picture (directional and DC modes). **Inter prediction** uses reference pictures. Motion estimation searches reference blocks for a matching region (e.g. minimize SAD, sum of absolute differences); motion compensation uses the selected motion vector to generate a prediction. Transmit motion information and a coded residual rather than the full block. Prediction alone does not compress unless residuals and side information are efficiently coded.

I pictures/slices use intra coding; P can use inter prediction from reference lists; B can use two reference lists and bidirectional prediction. They can also contain intra-coded blocks. Decode order can differ from display order. H.264 lecture pp. 50–65 describes macroblocks (16×16 luma, subdividable), slices, picture types, intra/inter modes and profiles. H.264 uses integer transform approximations and quantization, entropy coding (CAVLC/CABAC depending on profile), reconstruction in the encoder loop and in-loop deblocking. Profiles constrain supported tools; levels constrain resource requirements. This is a conceptual codec explanation, not a full bitstream implementation.

**Example:** when an object moves right by 5 pixels, a predictor based on a shifted reference may reduce residual energy dramatically compared with a same-location difference.

```python
frame1=f; frame2=np.roll(f,5,axis=1)
for dx in [0,3,5,8]:
    pred=np.roll(frame1,dx,axis=1); print('Shift',dx,'SAD',np.abs(frame2-pred).sum())
show(abs(frame2-frame1),'Uncompensated absolute residual'); show(abs(frame2-np.roll(frame1,5,axis=1)),'Compensated residual')
```

## Exam-style review

Original practice questions, not past exam questions.

1. A source has four equally likely symbols. What is its entropy?
2. In JPEG, which stage is primarily irreversible and why?
3. What is the distinction between motion estimation and compensation?

### Answers

1. 2 bits/symbol.
2. Quantization rounds divided coefficients; original coefficient precision is lost (chroma subsampling can also lose information).
3. Estimation finds motion vectors; compensation uses them to form prediction.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
