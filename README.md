# Thales Digits

Two small experiments on handwritten digits. One asks how much state a reversible classifier has to save. The other asks what happens when five learners combine their integer updates.

## Try it

Run from the repository root with Python 3.11 or newer. The first command works offline with the standard library and the included model.

```sh
python3 -IBS v2/demo.py
```

The demo draws a seven, encodes it, then gives the reader only the model and the saved state. The reader predicts a class and reconstructs the picture.

```text
     ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
     ██████████████████
     ▀▀▀▀▀▀▀▀▀▀▀▀▀████▀
                 ████
                ████
               ████
              ████
             ████
            ████
           ████
          ████

Predicted 7 | 98 state bytes | 283,024 model bytes
All 784 input bits recovered.
```

**98 bytes per image** is the same size as a packed 28 × 28 binary input. The reusable model takes **283,024 bytes**. The transform rearranges the information without losing bits. Grayscale detail is lost when the input is thresholded.

## What did we measure?

### 1. Can a classifier recover the binary input from its final state?

Yes, on all tested images. Reversibility did not give an accuracy or speed advantage over keeping the input bits unchanged.

| Input to the classifier | MNIST | Fashion-MNIST | MNIST time per image |
| --- | ---: | ---: | ---: |
| 32 reversible layers, Thales coordinates | 97.12% | 82.90% | 8.09 µs |
| Same construction, ordinary coordinate pairs | 97.22% | 82.96% | 8.11 µs |
| Unchanged packed input | 97.15% | 84.02% | 3.26 µs |

Each accuracy averages three seeds on the same 10,000 test images per dataset. Times come from the original one-thread M1 Max C++ path, including reconstruction. The Python demo is a separate reader. The small MNIST differences are within the paired uncertainty intervals.

[How the inverse works, original training code and saved results](v2/README.md) · [Per-model scores](v2/scores.csv) · [Paired comparisons](v2/paired.csv)

### 2. Can five independently updated classifiers learn together?

On UCI Optical Digits, five updates from a shared parent combined in all 120 orders to give the same integer sum. **Scaling mattered.** Averaging those updates came within one correct prediction of pooled training. Simply adding them lost 165 correct predictions relative to the parent.

| Model | Correct out of 1,797 | Accuracy |
| --- | ---: | ---: |
| Shared parent | 1,650 | 91.82% |
| Best individual learner | 1,683 | 93.66% |
| Sum of five updates | 1,485 | 82.64% |
| Mean of five updates | 1,691 | 94.10% |
| Trained on the pooled examples | 1,692 | 94.16% |

Run the original verifier with the standard library. It downloads the public UCI dataset, checks both source files and verifies the result digest.

```sh
python3 -IBS optdigits/verify_merge.py
```

These are five training partitions on one computer. This experiment measures the merge rule on one fixed split. It establishes neither network performance nor a general equivalence to pooled training.

[Training split, exact arithmetic and verification](optdigits/README.md) · [Result counts](optdigits/results.csv)

## Files and provenance

The [checksum list](SHA256SUMS) covers the source, documentation, measurements and 18 V2 models. Run `shasum -a 256 -c SHA256SUMS` from the repository root to verify a checkout. Training datasets and original test images are excluded. Each experiment links to its data source and verifies inputs when downloaded.
