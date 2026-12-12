# Part 1: DAFE + quadratic maximum likelihood

Image 1280 lines × 307 columns × 191 bands. 35 training fields (6,531 pixels); 60 test fields from dctest.project (8,079 pixels). DAFE computed on 18 spectral subclasses (up to 17 features); equal prior probabilities.

## Information classes and spectral subclasses

| Information class | Training fields | Training pixels | Spectral subclasses (pixels) |
|---|---|---|---|
| Roof | R1, R2, R4, R5, R6, R7, R8, R10 | 1,330 | Roof-1 (383), Roof-2 (522), Roof-3 (157), Roof-4 (222), Roof-5 (46) |
| Street | S1, S2, S3 | 623 | Street (623) |
| Path | P1, P3, P4, P5 | 346 | Path-1 (30), Path-2 (316) |
| Grass | G1, G2, G3, G4 | 1,202 | Grass-1 (490), Grass-2 (660), Grass-3 (52) |
| Trees | T1, T2, T3, T4 | 957 | Trees-1 (440), Trees-2 (517) |
| Water | W1, W2, W3, W4, W5 | 1,509 | Water-1 (217), Water-2 (959), Water-3 (333) |
| Shadow | SH1, SH2, SH3, SH4, SH5, SH6, SH7 | 564 | Shadow-1 (423), Shadow-2 (141) |

## Training fields

| Field | Class | Lines | Columns | Pixels |
|---|---|---|---|---|
| R1 | Roof | 518–538 | 9–13 | 105 |
| R2 | Roof | 575–600 | 23–27 | 130 |
| R4 | Roof | 570–610 | 263–267 | 205 |
| R5 | Roof | 585–610 | 207–212 | 156 |
| R6 | Roof | 1012–1025 | 55–75 | 294 |
| R7 | Roof | 1163–1172 | 153–162 | 100 |
| R8 | Roof | 1158–1170 | 125–140 | 208 |
| R10 | Roof | 599–602 | 52–84 | 132 |
| S1 | Street | 430–490 | 250–254 | 305 |
| S2 | Street | 545–546 | 150–200 | 102 |
| S3 | Street | 815–820 | 140–175 | 216 |
| P1 | Path | 650–720 | 172–173 | 142 |
| P3 | Path | 880–930 | 177–178 | 102 |
| P4 | Path | 705–707 | 152–168 | 51 |
| P5 | Path | 872–874 | 152–168 | 51 |
| G1 | Grass | 165–185 | 208–225 | 378 |
| G2 | Grass | 362–377 | 188–203 | 256 |
| G3 | Grass | 775–800 | 157–168 | 312 |
| G4 | Grass | 1100–1115 | 160–175 | 256 |
| T1 | Trees | 110–130 | 178–192 | 315 |
| T2 | Trees | 408–420 | 63–72 | 130 |
| T3 | Trees | 1110–1125 | 255–270 | 256 |
| T4 | Trees | 1200–1215 | 190–205 | 256 |
| W1 | Water | 140–170 | 151–157 | 217 |
| W2 | Water | 270–285 | 205–220 | 256 |
| W3 | Water | 290–310 | 10–25 | 336 |
| W4 | Water | 5–30 | 2–15 | 364 |
| W5 | Water | 1030–1050 | 163–178 | 336 |
| SH1 | Shadow | 680–737 | 81–82 | 116 |
| SH2 | Shadow | 946–1000 | 7–8 | 110 |
| SH3 | Shadow | 772–815 | 83–84 | 88 |
| SH4 | Shadow | 1011–1044 | 32–33 | 68 |
| SH5 | Shadow | 603–604 | 51–82 | 64 |
| SH6 | Shadow | 617–647 | 34–35 | 62 |
| SH7 | Shadow | 515–542 | 5–6 | 56 |

## Accuracy vs number of DAFE features

| DAFE features | Training (%) | Test (%) | Test kappa |
|---|---|---|---|
| 1 | 65.66 | 42.44 | 0.317 |
| 2 | 90.92 | 92.45 | 0.891 |
| 3 | 94.93 | 94.76 | 0.923 |
| 4 | 96.80 | 94.10 | 0.913 |
| 5 | 97.41 | 94.27 | 0.916 |
| 6 | 97.87 | 93.25 | 0.902 |
| 7 | 98.09 | 94.52 | 0.921 |
| 8 | 98.27 | 95.15 | 0.930 |
| 9 | 98.24 | 93.19 | 0.901 |
| 10 | 98.22 | 92.59 | 0.892 |
| 11 | 98.61 | 92.62 | 0.892 |
| 12 | 98.61 | 92.44 | 0.890 |
| 13 | 98.74 | 92.78 | 0.896 |
| 14 | 98.73 | 92.90 | 0.897 |
| 15 | 98.79 | 93.53 | 0.906 |
| 16 | 98.85 | 94.16 | 0.915 |
| 17 | 98.91 | 94.07 | 0.914 |

## Accuracy tables

### 5 DAFE features

| Class | Training accuracy (%) | Test accuracy (%) | Test pixels |
|---|---|---|---|
| Roof | 94.7 | 99.1 | 3,834 |
| Street | 93.1 | 81.2 | 416 |
| Path | 98.0 | 89.7 | 175 |
| Grass | 99.1 | 85.1 | 1,928 |
| Trees | 96.8 | 100.0 | 405 |
| Water | 99.9 | 99.9 | 1,224 |
| Shadow | 98.9 | 55.7 | 97 |
| **Overall** | **97.41** | **94.27** | 8,079 |
| Kappa | 0.969 | 0.916 | |

**Training confusion matrix**

| Reference \ Classified | Roof | Street | Path | Grass | Trees | Water | Shadow | Total | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| Roof | 1,260 | 28 | 0 | 0 | 6 | 0 | 36 | 1,330 | 94.7 |
| Street | 24 | 580 | 0 | 0 | 9 | 0 | 10 | 623 | 93.1 |
| Path | 0 | 0 | 339 | 7 | 0 | 0 | 0 | 346 | 98.0 |
| Grass | 0 | 0 | 0 | 1,191 | 11 | 0 | 0 | 1,202 | 99.1 |
| Trees | 13 | 6 | 0 | 12 | 926 | 0 | 0 | 957 | 96.8 |
| Water | 1 | 0 | 0 | 0 | 0 | 1,508 | 0 | 1,509 | 99.9 |
| Shadow | 3 | 2 | 0 | 0 | 0 | 1 | 558 | 564 | 98.9 |
| **Total** | 1,301 | 616 | 339 | 1,210 | 952 | 1,509 | 604 | 6,531 | |

**Test confusion matrix**

| Reference \ Classified | Roof | Street | Path | Grass | Trees | Water | Shadow | Total | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| Roof | 3,798 | 16 | 0 | 0 | 20 | 0 | 0 | 3,834 | 99.1 |
| Street | 68 | 338 | 0 | 0 | 4 | 0 | 6 | 416 | 81.2 |
| Path | 4 | 0 | 157 | 14 | 0 | 0 | 0 | 175 | 89.7 |
| Grass | 263 | 0 | 0 | 1,641 | 24 | 0 | 0 | 1,928 | 85.1 |
| Trees | 0 | 0 | 0 | 0 | 405 | 0 | 0 | 405 | 100.0 |
| Water | 1 | 0 | 0 | 0 | 0 | 1,223 | 0 | 1,224 | 99.9 |
| Shadow | 11 | 32 | 0 | 0 | 0 | 0 | 54 | 97 | 55.7 |
| **Total** | 4,145 | 386 | 157 | 1,655 | 453 | 1,223 | 60 | 8,079 | |

### 10 DAFE features

| Class | Training accuracy (%) | Test accuracy (%) | Test pixels |
|---|---|---|---|
| Roof | 95.9 | 95.6 | 3,834 |
| Street | 94.2 | 75.2 | 416 |
| Path | 99.4 | 89.7 | 175 |
| Grass | 99.3 | 86.2 | 1,928 |
| Trees | 99.3 | 100.0 | 405 |
| Water | 100.0 | 99.9 | 1,224 |
| Shadow | 98.8 | 55.7 | 97 |
| **Overall** | **98.22** | **92.59** | 8,079 |
| Kappa | 0.979 | 0.892 | |

**Training confusion matrix**

| Reference \ Classified | Roof | Street | Path | Grass | Trees | Water | Shadow | Total | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| Roof | 1,275 | 20 | 0 | 0 | 7 | 0 | 28 | 1,330 | 95.9 |
| Street | 20 | 587 | 0 | 0 | 8 | 0 | 8 | 623 | 94.2 |
| Path | 0 | 0 | 344 | 2 | 0 | 0 | 0 | 346 | 99.4 |
| Grass | 0 | 0 | 0 | 1,193 | 9 | 0 | 0 | 1,202 | 99.3 |
| Trees | 4 | 3 | 0 | 0 | 950 | 0 | 0 | 957 | 99.3 |
| Water | 0 | 0 | 0 | 0 | 0 | 1,509 | 0 | 1,509 | 100.0 |
| Shadow | 5 | 2 | 0 | 0 | 0 | 0 | 557 | 564 | 98.8 |
| **Total** | 1,304 | 612 | 344 | 1,195 | 974 | 1,509 | 593 | 6,531 | |

**Test confusion matrix**

| Reference \ Classified | Roof | Street | Path | Grass | Trees | Water | Shadow | Total | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| Roof | 3,666 | 6 | 0 | 0 | 162 | 0 | 0 | 3,834 | 95.6 |
| Street | 96 | 313 | 0 | 0 | 0 | 0 | 7 | 416 | 75.2 |
| Path | 15 | 0 | 157 | 3 | 0 | 0 | 0 | 175 | 89.7 |
| Grass | 237 | 0 | 0 | 1,662 | 29 | 0 | 0 | 1,928 | 86.2 |
| Trees | 0 | 0 | 0 | 0 | 405 | 0 | 0 | 405 | 100.0 |
| Water | 1 | 0 | 0 | 0 | 0 | 1,223 | 0 | 1,224 | 99.9 |
| Shadow | 31 | 12 | 0 | 0 | 0 | 0 | 54 | 97 | 55.7 |
| **Total** | 4,046 | 331 | 157 | 1,665 | 596 | 1,223 | 61 | 8,079 | |

## DAFE eigenvalues

52.9, 37, 20, 15.5, 13.4, 7.1, 5.98, 3.66, 2.91, 2.76, 2.31, 1.85, 1.44, 1.23, 0.743, 0.543, 0.158
