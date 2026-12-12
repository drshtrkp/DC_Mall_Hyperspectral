# Part 2: Algorithms and training samples

Entries are overall accuracy **training/test** (%) after grouping subclasses into the 7 information classes. Test set: 8,079 pixels in 60 test fields. "singular" = covariance matrices cannot be inverted (a subclass has no more pixels than features).

| Classifier | Min Dist. | Fisher Lin. Disc | Quadratic ML | ECHO | Corr (SAM) | Matched Filter (CEM) |
|---|---|---|---|---|---|---|
| **Baseline** (6,531 pixels, ~933 per class) | | | | | | |
| 1. Standard | 97/92 | 97/92 | 98/93 | 98/93 | 86/83 | 92/85 |
| LOOC | 97/92 | 97/92 | 98/93 | 98/93 | 86/83 | 92/85 |
| Enhanced | 95/92 | 94/92 | 91/82 | 88/83 | 80/77 | 79/85 |
| **1 Pixel/Training Field** (55 pixels) | | | | | | |
| 2. Standard | 100/84 | 100/81 | singular | singular | 93/81 | 100/58 |
| LOOC | 100/84 | 100/82 | 100/79 | 100/79 | 93/81 | 100/58 |
| Enhanced | 84/78 | 89/79 | 78/83 | 71/85 | 73/82 | 62/77 |

- **Baseline**: 6,531 training pixels in 18 subclasses (pixels per subclass 30–959); 10 DAFE features recomputed from this set; LOOC mixing values 1, 1, 1, 1, 0.75, 1, 1.25, 1, 1, 1, 0.75, 1, 1, 1, 1, 1, 1, 0.75
- **1 Pixel/Training Field**: 55 training pixels in 18 subclasses (pixels per subclass 3–4); 10 DAFE features recomputed from this set; LOOC mixing values 2.25, 3, 3, 1.25, 3, 1.75, 2.5, 2.25, 1.5, 1.75, 2, 2.25, 2, 2, 2, 2, 2.25, 3

## Per-class test accuracy (%), baseline training set, standard statistics

| Classifier (baseline, Standard) | Roof | Street | Path | Grass | Trees | Water | Shadow |
|---|---|---|---|---|---|---|---|
| Min Dist. | 95 | 92 | 85 | 83 | 100 | 100 | 81 |
| Fisher Lin. Disc | 95 | 92 | 85 | 83 | 100 | 100 | 81 |
| Quadratic ML | 96 | 75 | 90 | 86 | 100 | 100 | 56 |
| ECHO | 96 | 82 | 89 | 86 | 100 | 100 | 56 |
| Corr (SAM) | 73 | 94 | 97 | 86 | 99 | 100 | 81 |
| Matched Filter (CEM) | 83 | 96 | 61 | 80 | 99 | 100 | 43 |

## Notes

- Min. Dist., Fisher LD, Quadratic ML and ECHO work on the DAFE features; SAM and CEM work on the original 191 bands. Min. Dist., SAM and CEM use only class means, so LOOC equals Standard for them.
- Enhanced statistics: EM with 20,000 unlabelled pixels, started from the LOOC estimates (so it also runs when the standard covariances are singular).
- ECHO: 2x2 cells, homogeneity threshold 1.0.
