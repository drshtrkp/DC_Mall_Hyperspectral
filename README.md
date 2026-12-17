# Hyperspectral land-cover mapping in Washington, DC

Each pixel in the airborne **HYDICE Washington DC Mall** image contains 191 spectral measurements. I rebuilt my Purdue University remote sensing project in Python to turn those measurements into a map of seven classes — roof, street, path, grass, trees, water and shadow.

Using eight features extracted by discriminant analysis (DAFE), a quadratic maximum likelihood classifier correctly labelled **7,687 of 8,079 test pixels (95.15%)**. With just three features, it reached **94.76%**. The difference was 31 pixels.

[Run the experiments](#run-the-experiments) · [Inspect the test fields](results/part1/training_and_test_fields.png) · [Explore the results](results/)

<p align="center">
  <a href="results/part3/DBFE_10features_maps.png"><img src="results/part3/DBFE_10features_maps.png" width="535" alt="The National Mall in colour infrared, the ten-feature DBFE land-cover map, and a map of how closely each pixel fits its assigned class"></a>
</p>

*The Reflecting Pool appears almost black in the infrared composite (left) and blue in the map produced with ten decision boundary features (DBFE, centre). The right panel shows how closely each pixel fits its assigned spectral subclass. Lighter areas indicate a closer fit.*

## Where did the shadows go?

The DBFE map above scored **94.97% overall**. It identified **99.0% of water pixels** but only **56.7% of shadows**. The test fields contain 3,834 roof pixels and just 97 shadow pixels, so overall accuracy gives little weight to shadow errors.

Water and shadows both look dark in the infrared image. To check whether the classifier confused them, I examined the [confusion matrix for a second model](results/part1/part1_report.md). Of the 97 shadow pixels, the ten-feature DAFE model recognised 54 and labelled the rest as **roof (31)** or **street (12)**. None went to water.

## Comparing three ways to extract features

I selected **35 training fields** (6,531 pixels) across the 1,280 × 307 image. The [MultiSpec project](data/dctest.project) supplies **60 test fields** (8,079 pixels). The code checks that the two sets share no pixels.

To capture differences between materials, I ran k-means within each labelled class. Roofs alone split into five spectral groups. The classifier fits a Gaussian distribution to each of the 18 resulting subclasses and maps its predictions back to the seven labels.

I kept the classifier and fields fixed and varied the number of features from 1 to 15. Each feature combines measurements from the original spectral bands.

| Feature extraction method | What it captures | Peak test accuracy | At 10 features |
|---|---|---:|---:|
| **DAFE** · Discriminant Analysis Feature Extraction | Separation between subclass means relative to variation within each subclass | **95.15%** at 8 | 92.59% |
| **DBFE** · Decision Boundary Feature Extraction | Directions perpendicular to the boundaries between predicted classes | **94.97%** at 10 | **94.97%** |
| **NWFE** · Nonparametric Weighted Feature Extraction | Differences between local averages, weighted towards samples near class boundaries | **93.38%** at 7 | 92.91% |

![Test accuracy by feature count. DAFE peaks at eight features, and DBFE leads from ten through fifteen.](results/part3/accuracy_vs_features.png)

With ten features, DBFE identified **93.8% of street pixels** compared with 75.2% for DAFE. NWFE had the highest recall for **paths (97.1%)** and **shadows (66.0%)**. For a pedestrian map, I would test NWFE first and check how often it mistakes other surfaces for paths.

**Evaluation scope** · The [comparison](results/part3/part3_report.md) reports the best observed scores on the same test fields across multiple feature counts. Transfer to a new flight line or city remains untested.

## What happens with only 55 training pixels?

I compared minimum distance, Fisher linear discriminant, quadratic maximum likelihood, a simplified spatial classifier (ECHO), spectral angle mapping (SAM) and constrained energy minimisation (CEM). The first four use ten DAFE features. SAM and CEM use all 191 bands.

Sampling 55 pixels from the existing subclasses left only three or four examples per subclass. That is too few to estimate an invertible ten-dimensional covariance matrix for quadratic maximum likelihood or ECHO.

| Approach on the reduced set | Test accuracy |
|---|---:|
| Minimum distance with standard estimates | 84.27% |
| ECHO with leave-one-out covariance estimation | 78.64% |
| ECHO with expectation-maximisation using 20,000 unlabelled pixels | **84.50%** |

Adding unlabelled pixels helped ECHO with few labels. With all 6,531 training pixels, standard ECHO scored 93.02% and the enhanced version fell to 82.63%. [See the full results](results/part2/part2_results.json).

## Can seven prototypes reproduce a k-means map?

This experiment measures **agreement with a computer-generated segmentation**. The seven cluster IDs have no assigned land-cover meaning.

1. Standardise the spectra. Compute three [diffusion-map coordinates](results/diffusion_kmeans_pso/step1_diffusion_maps.png) for visualisation and ten principal components (PCA) for clustering.
2. Fit k-means to the full scene. Sample 19,648 training pixels and 58,944 separate test pixels from the seven clusters.
3. Use particle swarm optimisation (PSO) to find seven centres from a subset of 5,000 training pixels. Initialise one particle with k-means, then match the final centres to the training cluster IDs and assign each test pixel to its nearest centre.

On the 58,944 test pixels, the nearest-neighbour classifier (1-NN) matched **98.29%** of the k-means labels using **seven centres**. Using all 19,648 training pixels as reference points gave **97.46%** agreement.

[Compare the two maps and their disagreements](results/diffusion_kmeans_pso/step2_3_thematic_maps.png) · [Inspect the run configuration and metrics](results/diffusion_kmeans_pso/metrics.json)

## Run the experiments

You need Git and Python 3. A CPU is sufficient. The repository includes the test fields and saved results. The image is a separate download of about 150 MB.

```bash
git clone https://github.com/drshtrkp/DC_Mall_Hyperspectral.git
cd DC_Mall_Hyperspectral
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
```

The [download script](scripts/download_data.py) uses a [Hugging Face mirror](https://huggingface.co/datasets/danaroth/washington_dc_mall). If the download fails, get the image from [Purdue MultiSpec](https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html) and save it as `data/dc.tif`.

Run any experiment independently. These commands write fresh outputs under `runs/` and preserve the committed examples in `results/`.

```bash
python part1_dafe_quadratic_ml.py --out runs/part1
python part2_classifiers_training_size.py --out runs/part2
python part3_feature_extraction.py --out runs/part3
python final_project_diffusion_kmeans_pso.py --out runs/clustering
```

To check the clustering pipeline without the image, skip the download and run this synthetic example after installing the dependencies.

```bash
python final_project_diffusion_kmeans_pso.py --synthetic --ds-step 40 --iters 20 --out runs/synthetic
```

<details>
<summary>Run in Google Colab</summary>

Open the [notebook](notebooks/DC_Mall_Colab.ipynb) in Colab. Its first code cell uses a different repository name. Replace that cell with the commands below, then run the remaining cells in order.

```python
!git clone https://github.com/drshtrkp/DC_Mall_Hyperspectral.git
%cd DC_Mall_Hyperspectral
!python -m pip install -q -r requirements.txt
```

</details>

## Repository guide

| Experiment | Python entry point | Saved report |
|---|---|---|
| Training fields and map accuracy | [Part 1](part1_dafe_quadratic_ml.py) | [Fields and confusion matrices](results/part1/part1_report.md) |
| Classifier performance with limited labels | [Part 2](part2_classifiers_training_size.py) | [Training-size comparison](results/part2/part2_report.md) |
| Spectral feature extraction | [Part 3](part3_feature_extraction.py) | [Accuracy by feature and class](results/part3/part3_report.md) |
| Clustering and prototype classification | [Final project](final_project_diffusion_kmeans_pso.py) | [Segmentation summary](results/diffusion_kmeans_pso/summary.md) |

Parts 2 and 3 import the training and test preparation code from Part 1. The [dcmall package](dcmall/) contains the image readers, diffusion maps, PSO, evaluation and plotting functions.

## From MultiSpec and MATLAB to Python

I originally developed these experiments in MultiSpec and MATLAB for **ECE 57700, Engineering Aspects of Remote Sensing**, at Purdue University. The Python version brings the field definitions, feature extraction, classification and evaluation together in four runnable experiments.

In this GeoAI project, inspecting the map changed how I sampled the data. An early model labelled parts of the Potomac River and Capitol Reflecting Pool as roofs. I added a training field at each site to capture a wider range of water spectra. In the final [ten-feature DAFE run](results/part1/part1_report.md), the model correctly identified 1,223 of 1,224 water pixels.

<details>
<summary>Methods and reading</summary>

- D. Landgrebe (2003). *Signal Theory Methods in Multispectral Remote Sensing*. Wiley.
- C. Lee and D. Landgrebe (1993). Feature extraction based on decision boundaries. *IEEE TPAMI*.
- B.-C. Kuo and D. Landgrebe (2004). Nonparametric weighted feature extraction for classification. *IEEE TGRS*.
- J. Hoffbeck and D. Landgrebe (1996). Covariance matrix estimation and classification with limited training data. *IEEE TPAMI*.
- B. Shahshahani and D. Landgrebe (1994). The effect of unlabeled samples in reducing the small sample size problem. *IEEE TGRS*.
- R. Kettig and D. Landgrebe (1976). Classification of multispectral image data by extraction and classification of homogeneous objects. *IEEE Transactions on Geoscience Electronics*.
- R. Coifman and S. Lafon (2006). Diffusion maps. *Applied and Computational Harmonic Analysis*.
- D. van der Merwe and A. Engelbrecht (2003). Data clustering using particle swarm optimization. *IEEE CEC*.

</details>

**Darshita Patel** · [Portfolio](https://drshtrkp.com) · [LinkedIn](https://www.linkedin.com/in/drshtrkp/) · [GitHub](https://github.com/drshtrkp)

The [MIT licence](LICENSE) covers the code. The [DC Mall imagery](data/README.md) is provided with permission from the Spectral Information Technology Application Center of Virginia, which collected it.
