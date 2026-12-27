# Combining five integer updates

This is a local simulation on the [UCI Optical Recognition of Handwritten Digits dataset](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998), shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each example has 64 features from an 8 × 8 grid. It is a different dataset from MNIST.

## Reproduce the result

From the repository root with Python 3.11 or newer and internet access, run

```sh
python3 -IBS optdigits/verify_merge.py
```

The unmodified [verifier](verify_merge.py) downloads the UCI ZIP into memory, validates the two data files, and prints a JSON report. It checks the digest of the complete canonical report, including prediction hashes and the order check. The expected last line is

```text
VERIFIED a161c031bf4dee54536618a06d66aa00ce9bd6b497f6da9ddbaf2ed37cb1303c
```

## What each learner sees

1. Deterministically order the 3,823 training examples by the hash of each labeled row. Use 823 to set the centering means and train a shared parent for three passes.
2. Deal the remaining 3,000 rows into five disjoint groups of 600. Starting from the parent, update both layers of each 64 → 16 → 10 integer ReLU classifier for two passes. The pooled control starts from the same parent and trains for two passes on all 3,000 rows.
3. Store the difference between each learner and the parent as 1,210 signed 32-bit integers in little-endian order. Each update takes **4,840 bytes** and the five bodies take **24,200 bytes**. This excludes the parent, centering values, code and metadata.
4. Evaluate on all 1,797 official test rows. The [counts](results.csv) include every individual learner and the two primary merge rules. The verifier also reports other comparison rules and how often the merged predictions fix or break a parent decision.

## Why the two merges differ

Each learner sends its change relative to the same parent. The unscaled merge adds all five changes to the parent. The mean adds the changes to five copies of the parent, divides by five, and rounds each coordinate once to the nearest integer. The verifier checks the sum against all 120 contributor orders and the mean against the average of the five final models.

The same contributors give **1,485** correct predictions with the sum and **1,691** with the mean. Pooled training gives **1,692**. A one-answer difference in totals does not imply the models agree on every answer or that the two methods are equivalent. All five learners share a parent and preprocessing. There is no physical network or privacy mechanism in this experiment.
