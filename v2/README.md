# Thales V2 · Reversible classification

The reader receives a fixed trained model and a **98-byte state**. From these it predicts a class and recovers the binary image. It has no access to the encoder’s input or scratch memory. A class ID alone cannot reconstruct an image.

## Try one image

From this directory, use Python 3.11 or newer. [The portable example](demo.py) is a small reader for the included seed-17 MNIST Split model. It draws its own seven, so no download or training is needed.

```sh
python3 -IBS demo.py
```

On Apple Silicon with the command line tools, you can pass the same state to the original C++ reader. Its 99 output bytes contain the prediction followed by 98 bytes of recovered input. Use trusted, verified model files.

```sh
clang++ -O3 -mcpu=apple-m1 -std=c++17 -DSTANDALONE state.cpp -o read-state
python3 -IBS demo.py --state | ./read-state models/MNIST-17-SplitMLP-L32.bin > recovered.bin
python3 -B -c 'from pathlib import Path; import demo; b = Path("recovered.bin").read_bytes(); assert b == bytes([7]) + demo.pack(demo.seven()); print("Predicted 7 and recovered all 784 bits")'
```

## How the inverse works

Threshold pixels at 128. Each 2 × 2 tile stores four bits in the order top left, top right, bottom left, bottom right. Each byte holds two tiles, earlier tile first in the low nibble. A 28 × 28 image has 196 tiles.

For bits A, B, C and D, the Thales controller uses the pair (2A + 2B + C + D − 3, A − B + 2C − 2D). The comparison controller uses (2(A+2B) − 3, 2(C+2D) − 3). The state stores only the tile labels.

Each layer computes a control bin from the tiles **outside** its write set. The weights on all targets of that layer are zero. The bin selects a permutation of the 16 tile labels. After the write, the tiles used to choose the permutation are still unchanged, so the reader can recompute the same bin and apply the inverse permutation. Reversing the layers in order undoes the entire transform.

The first four layers change up to seven tiles each, the next 28 up to six each. Together they target all 196 positions once. The selected `Split` variant visits low-entropy positions first and divides the labels into two groups of eight by foreground count. Within a group it learns conditional permutations. The classifier sees the unpacked state through a 784 → 192 → 10 ReLU network. It has no role in the inverse.

## Results and limitations

Both datasets use the first 55,000 official training examples for training, the remaining 5,000 for validation and all 10,000 official test images for evaluation. Each row averages the same test images over seeds 17, 43 and 79. The experiments were exploratory. Earlier test results informed design choices.

| Dataset | Method | Correct at seeds 17 / 43 / 79 | Mean accuracy | Bit errors | Median µs per image |
| --- | --- | --- | ---: | ---: | ---: |
| MNIST | Split | 9,713 / 9,695 / 9,729 | 97.12% | 0 | 8.09 |
| Fashion-MNIST | Split | 8,314 / 8,306 / 8,251 | 82.90% | 0 | 8.08 |

The model takes 2,264,192 bits, or 283,024 bytes, including weights, tables and metadata. With a shared model the persistent size is **283,024 + 98 × number of images** in bytes, excluding external indices and labels. The 98 bytes equal the size of the packed input. No grayscale recovery or compression below that fixed length is claimed.

The [paired intervals](paired.csv) show why the controls matter. On MNIST the difference between Split and the unchanged-input MLP is −0.027 percentage points with a 95% interval of −0.223 to +0.177. On Fashion-MNIST it is −1.113 points with an interval of −1.523 to −0.713. The intervals resample test images, holding seeds paired. They do not account for model selection. Ordinary coordinate pairs match the Thales result within uncertainty on both datasets.

The original timings use one Apple M1 Max CPU thread and the [native reader](state.cpp). They cover expansion, updates, serialization, classification, inversion and repacking. Each seed contributes the median of nine warmed rounds. The table shows the median across seeds. Binarization, training, disk access, allocation and process startup are excluded. The standalone Python demo is outside these measurements.

## Evidence

- [Scores and hashes](scores.csv), [summary](summary.csv), [nine timing rounds](rounds.csv) and [paired differences](paired.csv) cover 336 original exports. The [separate refinement](refinement/) adds 36.
- [18 model binaries](models/) cover the Split, SplitPair and unchanged-input Zero MLPs across both datasets and all three seeds. The complete tables include other variants so the comparisons are visible. Regenerate the other binaries and per-image predictions with the commands below.
- Across all 360 non-identity exports, the original readers recorded zero differences in 2,822,400,000 test bits and 144,506,880 probe bits. These totals count repeated checks across models. There are 20,000 distinct test positions across the datasets. Each model also saw 256 constant-byte and 256 pseudorandom probes.

## Reproduce training

The original training environment used Python 3.12.13, NumPy 2.5.5, PyTorch 2.16.0 and Apple’s MPS backend. The native measurements use Apple Clang 17 and ARM dot-product instructions. Training uses floating point. Exported weights are INT8 with fixed-point rescaling at inference. The scripts fetch [MNIST](https://keras.io/api/datasets/mnist/) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) from the Keras data mirror and [check their hashes](targets.py).

Run from this directory. Use a fresh working directory after any training change because fitting resumes files by name. Regenerated fits and timings may vary.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5 torch==2.16.0
.venv/bin/python -B targets.py work
.venv/bin/python -B fit.py work
.venv/bin/python -B ordered.py work
.venv/bin/python -B head.py work
.venv/bin/python -B measure.py work rerun
.venv/bin/python -B summary.py rerun
.venv/bin/python -B measure.py work rerun/refinement local
.venv/bin/python -B summary.py rerun/refinement
```

The [teacher](targets.py) supplies training features and soft targets. [Controller fitting](fit.py) and [ordered fitting](ordered.py) estimate masked rows and conditional tile permutations. [Classifier training](head.py) fits the final MLP. [Export and measurement](measure.py) checks the fresh native reader against original inputs. [Summarization](summary.py) verifies the new model digests against the corresponding score rows and computes paired intervals.
