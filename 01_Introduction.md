## 1. Introduction
*Source: Introduction.pdf, pp. 1–23.*

Digital image processing transforms sampled visual information using algorithms. The input may come from visible light, X-rays, gamma rays, infrared, radar, ultrasound or computer-generated imagery. The lecture illustrates satellite environmental monitoring (pp. 11–13), medical imaging (p. 16), manufacturing inspection and recognition (pp. 14–15).

A typical workflow is acquisition → digitization → preprocessing → segmentation → representation/features → interpretation. Compression supports storage and transmission throughout the workflow.

- **Enhancement:** make information easier to see; the desired appearance depends on the task (e.g. brighten a dark image, pp. 20–22).
- **Restoration:** estimate the original image using a degradation/noise model.
- **Segmentation:** divide the image into meaningful regions.
- **Representation:** describe regions or boundaries compactly.
- **Recognition:** assign meaning to objects or features.

The same operation may help one task and harm another: smoothing suppresses noise but can destroy fine details. The introductory syllabus also includes feature points, multiresolution representation and object detection.

**Check:** Why is improving visibility not equivalent to recovering lost information? Saturated pixels, for example, may have lost their original distinctions permanently.

## Source and notation notes

The chapter map at the top lists every uploaded source. The original slide decks include visual examples and some image-only pages; this notebook synthesizes their main concepts instead of reproducing every figure. Standard mathematical definitions are used for the unit step ($H(t)=1$ for $t>0$), RMS error, and grayscale storage where the supplied slides have apparent typographical errors. Hough signs, indexing, rounding, FFT normalization and unary coding are explicitly chosen conventions. The geometry chapter covers the geometric transformations, spatial search and feature matching actually represented in the supplied files; no standalone 3D camera-calibration lecture was supplied. The Python examples are supplementary demonstrations, not claims that the lecture uses those exact library implementations.
