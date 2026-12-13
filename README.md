# Almost-sure recovery in depth-three matrix factorization of size two

Yitzchak Shmalo

Gusev, Golikov and Yarotsky study gradient flow for deep linear networks started from a small Gaussian initialization, and note that recovery of the target is not established for three or more factors. Let three real 2×2 matrices follow Euclidean gradient flow for the squared Frobenius distance of their product to diag(2,1). The product converges to the target for Lebesgue-almost every initialization, so recovery holds with probability one for independent Gaussian entries of every positive variance. The same proof applies to every 2×2 target with distinct nonzero singular values. The rank-one limits are non-strict saddles; near them the center dynamics is, to leading order, the gradient flow of the product of three scalar coordinates.

DOI: [10.5281/zenodo.25151634](https://doi.org/10.5281/zenodo.25151634) (all versions; this version [10.5281/zenodo.25159377](https://doi.org/10.5281/zenodo.25159377))

## Files

- `almost-sure-recovery-in-depth-three-matrix-factorization-of-size-two.tex`, `almost-sure-recovery-in-depth-three-matrix-factorization-of-size-two.pdf`: the paper.
- `check_algebra.py`: checks in exact rational arithmetic the low-order expansion of the loss in the chart, the projected Gram blocks, the boundary examples and the angular critical points of the cubic; output in `CHECK.log` (run as `python3 check_algebra.py`).

The script needs only Python 3 and its standard library. The proof does not depend on it.
