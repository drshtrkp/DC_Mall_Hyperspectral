# Washington DC Mall Hyperspectral Data Analysis

Supervised and unsupervised classification of the **HYDICE Washington DC Mall** hyperspectral image (191 bands, 0.4–2.4 µm) in Python. This repository rebuilds, from MultiSpec and MATLAB, my hyperspectral projects for **ECE 57700 Engineering Aspects of Remote Sensing at Purdue University**:

| Part | Question | Script | Headline result |
|---|---|---|---|
| 1 | Quadratic maximum likelihood with **DAFE** features: thematic map of 7 ground-cover classes | `part1_dafe_quadratic_ml.py` | **95.2%** test accuracy (8 features) |
| 2 | How do **6 classifiers × 3 statistics estimators** behave with large vs tiny training sets? | `part2_classifiers_training_size.py` | Quadratic ML/ECHO best with plenty of data; singular with 3 pixels/class; LOOC rescues them |
| 3 | **DAFE vs DBFE vs NWFE** feature extraction | `part3_feature_extraction.py` | DBFE best from 10 features (95.0%) |
| Extra | Final project: **diffusion maps**, **k-means** (k = 7), **PSO clustering + 1-NN** | `final_project_diffusion_kmeans_pso.py` | **98.3%** test accuracy (original MATLAB result: 99.88%) |

All numbers below come from running the scripts in this repository on `dc.tif`; every run takes under 2 minutes on a laptop CPU.

![Thematic map, Part 1](results/part1/thematic_map_10features.png)

## Data

HYDICE airborne flight line over the Washington DC Mall, 23 August 1995: **1280 lines × 307 pixels × 191 bands** (the course brief quotes 1208 lines; the distributed `dc.tif` has 1280). Bands in the opaque 0.9 and 1.4 µm water-absorption regions have been removed from the original 210. Colour-IR views use bands 60, 27 and 17.

| File | Where |
|---|---|
| `data/dc.tif` (~150 MB, not in git) | `python scripts/download_data.py`, or Purdue MultiSpec [Hyperspectral Images](https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html) |
| `data/dctest.project` (included) | MultiSpec project file with the **60 test fields** (8,079 pixels) for Roof, Street, Path, Grass, Trees, Water, Shadow |

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py                 # or copy dc.tif into data/
python part1_dafe_quadratic_ml.py               # results/part1/
python part2_classifiers_training_size.py       # results/part2/
python part3_feature_extraction.py              # results/part3/
python final_project_diffusion_kmeans_pso.py    # results/diffusion_kmeans_pso/
```

Parts 2 and 3 import the training fields and subclasses from Part 1, so all three use the same training statistics. You can also open [`notebooks/DC_Mall_Colab.ipynb`](notebooks/DC_Mall_Colab.ipynb) in Google Colab and run all cells.

---

## Part 1: DAFE + quadratic maximum likelihood

**Training fields.**
- 35 rectangular fields (6,531 pixels), placed by visual interpretation of the colour-IR image and spread along the whole flight line.
- Each field was checked for homogeneity using brightness variation and NDVI.
- **No field overlaps a test field**; the script refuses to run if one does.
- Shadow fields are 2-pixel strips along building walls where every pixel is dark but not water, the same shape as the test shadow fields.
- After a first run mislabelled the Potomac and the Capitol Reflecting Pool as Roof, two water fields were added there. This took Water from 78% to 99.9%.

![Training and test fields](results/part1/training_and_test_fields.png)

**Spectral subclasses.** Each information class was split into spectral subclasses by k-means on its training pixels, giving 18 subclasses in total:

| Class | Subclasses |
|---|---|
| Roof | 5 (from white, brown, light, cyan and grey roof fields) |
| Grass | 3 |
| Water | 3 |
| Street, Path, Trees, Shadow | 1–2 each |

DAFE (Fisher discriminant analysis) is computed on the subclasses, and quadratic ML (one Gaussian per subclass, equal priors) is applied to the first *k* features.

| DAFE features | 1 | 2 | 3 | 5 | 8 | 10 | 17 |
|---|---|---|---|---|---|---|---|
| Training (%) | 65.7 | 90.9 | 94.9 | 97.4 | 98.3 | 98.2 | 98.9 |
| **Test (%)** | 42.4 | 92.4 | 94.8 | 94.3 | **95.2** | 92.6 | 94.1 |

Test accuracy per class with 10 features:

| Class | Test (%) |
|---|---|
| Roof | 95.6 |
| Street | 75.2 |
| Path | 89.7 |
| Grass | 86.2 |
| Trees | 100 |
| Water | 99.9 |
| Shadow | 55.7 |

Full tables and confusion matrices are in [results/part1/part1_report.md](results/part1/part1_report.md).

## Part 2: algorithms and training-set size

Entries are **training/test** overall accuracy (%).
- **Baseline:** the Part 1 training set.
- **1 Pixel/Training Field:** the upper-left pixel of each field, topped up to ≥ 3 pixels per subclass (55 pixels).

| | Min Dist. | Fisher LD | Quadratic ML | ECHO | Corr (SAM) | Matched Filter (CEM) |
|---|---|---|---|---|---|---|
| **Baseline** (6,531 px) | | | | | | |
| 1. Standard | 97/92 | 97/92 | 98/93 | 98/93 | 86/83 | 92/85 |
| LOOC | 97/92 | 97/92 | 98/93 | 98/93 | 86/83 | 92/85 |
| Enhanced | 95/92 | 94/92 | 91/82 | 88/83 | 80/77 | 79/85 |
| **1 Pixel/Training Field** (55 px) | | | | | | |
| 2. Standard | 100/84 | 100/81 | singular | singular | 93/81 | 100/58 |
| LOOC | 100/84 | 100/82 | 100/79 | 100/79 | 93/81 | 100/58 |
| Enhanced | 84/78 | 89/79 | 78/83 | 71/85 | 73/82 | 62/77 |

![Part 2 test accuracy](results/part2/part2_test_accuracy.png)

**What it shows.**
- **Complex classifiers need precise class statistics.** With ~930 pixels per class, the second-order classifiers (quadratic ML, ECHO) are the most accurate.
- **With 3–4 pixels per subclass, their covariance matrices become singular.** Simple minimum distance holds up best (84%), and training accuracy of 100% hides overfitting.
- **LOOC adapts its estimate to the sample size.** It picks a mixing value ≈ 1 (each subclass's own covariance) for the baseline and 2–3 (the shared covariance) for the tiny set, which makes ML and ECHO usable again.
- **Enhanced (EM) statistics help the small-sample second-order classifiers but hurt with the full set.** The unlabelled pixels pull the class models away from the training data.

**Implementation notes.**
- Min. Dist., Fisher LD, quadratic ML and ECHO use 10 DAFE features. SAM and CEM use the 191 bands.
- ECHO is a simplified version of Kettig & Landgrebe's method: homogeneous 2×2 cells are merged into objects, and each object is classified as a whole.

## Part 3: DAFE vs DBFE vs NWFE

Quadratic ML with the Part 1 training statistics, using the first *k* transformed features.

| Features | 1 | 2 | 3 | 5 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|
| DAFE (%) | 42.4 | 92.4 | **94.8** | **94.3** | **95.1** | 92.6 | 93.5 |
| DBFE (%) | **70.9** | 86.5 | 87.2 | 88.4 | 94.2 | **95.0** | **94.3** |
| NWFE (%) | 60.9 | 91.1 | 92.0 | 88.4 | 93.1 | 92.9 | 92.3 |

![Accuracy vs number of features](results/part3/accuracy_vs_features.png)

- **DAFE** is strongest with 2–3 features, but it can give at most (subclasses − 1) features. Its eigenfunctions are spiky and dominated by noisy infrared bands, because it inverts the within-class scatter.
- **DBFE** gives the best single feature and the best results from 10 features on, including Street 94% and Roof 99.9%. Its eigenfunctions are smooth bands of weight in the visible and near-infrared.
- **NWFE** gives the best Path (97%) and Shadow (66%) accuracy. It concentrates its weight on a few narrow bands at the edges of the water-absorption gaps.

Thematic and probability images for 10 features are in `results/part3/*_10features_maps.png`. The eigenfunction plots are in `results/part3/*_eigenfunctions.png`.

![DBFE eigenfunctions](results/part3/DBFE_eigenfunctions.png)

## Extra: diffusion maps, k-means and PSO + 1-NN

The final project (May 2024), originally in MATLAB, had three steps:
1. Reduce the image to 3 diffusion-map components. Here they are computed on every 10th pixel and extended to all pixels with the Nyström method.
2. Segment it into 7 classes with k-means.
3. Treat those classes as truth, then classify with PSO clustering (7 clusters) followed by 1-nearest-neighbour.

| Method | Train | Test |
|---|---|---|
| PSO (7 clusters) + 1-NN | 98.32% | **98.29%** |
| 1-NN on all training pixels | — | 97.46% |
| *Original MATLAB project (2024)* | | *99.88%* |

![Diffusion maps, k-means and PSO + 1-NN](results/diffusion_kmeans_pso/step2_3_thematic_maps.png)

**PSO implementation choices:**
- **Hybrid PSO** (van der Merwe & Engelbrecht): one particle starts from the k-means solution. Plain PSO stalled in poor local optima on the real image, scoring 57–97% depending on the random seed.
- **k-means and PSO run in the same 10-component PCA space.** Otherwise several equally good partitions exist and accuracy is unstable.

## Repository layout

```
├── part1_dafe_quadratic_ml.py              # Part 1
├── part2_classifiers_training_size.py      # Part 2
├── part3_feature_extraction.py             # Part 3
├── final_project_diffusion_kmeans_pso.py   # diffusion maps + k-means + PSO/1-NN
├── dcmall/                                 # helpers for the final-project pipeline
├── data/  dctest.project, README.md        # dc.tif goes here
├── scripts/download_data.py
├── notebooks/DC_Mall_Colab.ipynb
└── results/                                # reports (.md), figures, metrics (.json)
```

## References

1. D. Landgrebe, *Signal Theory Methods in Multispectral Remote Sensing*, Wiley, 2003. MultiSpec: L. Biehl & D. Landgrebe, Purdue University.
2. C. Lee, D. Landgrebe, "Feature extraction based on decision boundaries," *IEEE TPAMI*, 1993.
3. B.-C. Kuo, D. Landgrebe, "Nonparametric weighted feature extraction for classification," *IEEE TGRS*, 2004.
4. J. Hoffbeck, D. Landgrebe, "Covariance matrix estimation and classification with limited training data," *IEEE TPAMI*, 1996.
5. B. Shahshahani, D. Landgrebe, "The effect of unlabeled samples in reducing the small sample size problem," *IEEE TGRS*, 1994.
6. R. Kettig, D. Landgrebe, "Classification of multispectral image data by extraction and classification of homogeneous objects," *IEEE Trans. Geoscience Electronics*, 1976.
7. R. Coifman, S. Lafon, "Diffusion maps," *Applied and Computational Harmonic Analysis*, 2006.
8. D. van der Merwe, A. Engelbrecht, "Data clustering using particle swarm optimization," *IEEE CEC*, 2003.

## Author

**Darshita Patel**, MSc Artificial Intelligence and Data Science, University of East London<br>
[drshtrkp.com](https://drshtrkp.com) · [LinkedIn](https://www.linkedin.com/in/drshtrkp/) · [GitHub](https://github.com/drshtrkp) · d6shptl@hotmail.com

Code: MIT licence. The DC Mall image is provided with the permission of the Spectral Information Technology Application Center of Virginia, which collected it.
