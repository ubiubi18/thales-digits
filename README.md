# Thales Digits

## MNIST without a floating-point FFT

[integer.py](integer.py) computes only the 57 projections in [Miles Cranmer’s classifier](https://x.com/MilesCranmer/status/2137236204248764563). Six derivative planes reduce to four. Integer cosine coefficients replace the FFT. The powers wrap in signed 64 bits, then scoring uses unbounded integers.

| Official test images | Original NumPy | Integer | Different predictions |
| --- | ---: | ---: | ---: |
| Grayscale | 9,511 / 10,000 | 9,511 / 10,000 | 0 |
| Binary, pixel ≥ 128 | 9,385 / 10,000 | 9,385 / 10,000 | 0 |

Same 10,000 images twice. Agreement covers these inputs. The 154-byte source is Cranmer’s. This implementation is longer.

Run with Python and NumPy. Paste the 57 characters between the byte-string quotes in his post, including the space.

```sh
curl -fsSLo mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
python3 integer.py mnist.npz
```

Original prediction hashes (SHA-256 of one byte per digit, test order)

```text
gray    acb4d3bee83103f9416531a1b8737912e84c85a869e3886db05356c930c6eae4
binary  87d502b4965b817a3413801f45f56a2ac9c692b98c2a164ec44e21ea9042be03
```

## Reversible MNIST

[Thales V2](v2/demo.py) classifies a seven and recovers all 784 binary pixels. The **98 bytes** store one image. The model takes **283,024 bytes**. Across three seeds V2 scored 97.12%, versus 97.15% with unchanged input.

```sh
curl -fsSL https://raw.githubusercontent.com/ubiubi18/thales-digits/ba3b58070f2fa633efeeef3b284e123159e62fb7/v2/models/MNIST-17-SplitMLP-L32.bin | python3 v2/demo.py
```

## Five learners

[UCI Optical Digits](https://doi.org/10.24432/C50P49) · 823 shared examples, five disjoint groups of 600, 4,840 bytes per update. On 1,797 test digits the parent got **1,650** right, the sum **1,485**, the mean **1,691** and pooled training **1,692**. One local split.

```sh
python3 optdigits/verify_merge.py
```

[Original training code, models and measurements](https://github.com/ubiubi18/thales-digits/tree/ba3b58070f2fa633efeeef3b284e123159e62fb7)
