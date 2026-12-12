# Part 3: DAFE vs DBFE vs NWFE

Quadratic ML with the Part 1 training statistics (6,531 pixels, 18 subclasses) and test fields (8,079 pixels).

## Test accuracy vs number of features

| Features | DAFE test (%) | DBFE test (%) | NWFE test (%) |
|---|---|---|---|
| 1 | 42.44 | 70.90 | 60.86 |
| 2 | 92.45 | 86.51 | 91.05 |
| 3 | 94.76 | 87.20 | 91.97 |
| 4 | 94.10 | 88.35 | 83.08 |
| 5 | 94.27 | 88.39 | 88.35 |
| 6 | 93.25 | 90.38 | 89.10 |
| 7 | 94.52 | 91.50 | 93.38 |
| 8 | 95.15 | 94.16 | 93.12 |
| 9 | 93.19 | 94.19 | 93.28 |
| 10 | 92.59 | 94.97 | 92.91 |
| 11 | 92.62 | 94.76 | 91.60 |
| 12 | 92.44 | 93.60 | 91.60 |
| 13 | 92.78 | 93.89 | 91.66 |
| 14 | 92.90 | 94.06 | 91.47 |
| 15 | 93.53 | 94.27 | 92.30 |

Best: DAFE 95.15% with 8 features; DBFE 94.97% with 10 features; NWFE 93.38% with 7 features

## Per-class test accuracy with 10 features

| Class | DAFE test (%) | DBFE test (%) | NWFE test (%) |
|---|---|---|---|
| Roof | 95.6 | 99.9 | 99.7 |
| Street | 75.2 | 93.8 | 86.5 |
| Path | 89.7 | 91.4 | 97.1 |
| Grass | 86.2 | 84.0 | 76.1 |
| Trees | 100.0 | 100.0 | 99.0 |
| Water | 99.9 | 99.0 | 99.8 |
| Shadow | 55.7 | 56.7 | 66.0 |
| **Overall** | **92.59** | **94.97** | **92.91** |
| Training overall | 98.22 | 97.29 | 97.20 |

## Eigenvalues and eigenfunctions

| Method | Eigenvalues 1–5 | Bands with largest weights, eigenfunction 1 | eigenfunction 2 |
|---|---|---|---|
| DAFE | 52.9, 37, 20, 15.5, 13.4 | 170, 171, 155, 163, 160 | 142, 137, 147, 159, 177 |
| DBFE | 0.158, 0.0944, 0.0828, 0.0672, 0.0551 | 77, 78, 79, 80, 112 | 89, 97, 75, 93, 40 |
| NWFE | 1.35e+04, 5.04e+03, 1.67e+03, 914, 329 | 135, 133, 103, 104, 134 | 134, 191, 188, 190, 103 |

## Notes

- DAFE: median probability of assigned class 1%
- DBFE: 11,951 decision-boundary points; median probability of assigned class 16%
- NWFE: median probability of assigned class 11%
