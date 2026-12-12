# DC Mall results

- Data: data/dc.tif 1280 x 307 x 191
- Diffusion maps on every 10th pixel (3968 pixels), alpha = 1.0, eigenvalues 0.9998, 0.9954, 0.9722
- k-means (k = 7) on pca; class sizes: 1: 76,442, 2: 66,978, 3: 60,628, 4: 60,040, 5: 53,632, 6: 46,238, 7: 29,002
- Training pixels 19,648 (5% per class), testing pixels 58,944 (15% per class); PSO and 1-NN on 10 PCA components

| Method | Train accuracy | Test accuracy | Test kappa |
|---|---|---|---|
| PSO (7 clusters) + 1-NN | 98.32% | 98.29% | 0.9799 |
| 1-NN on raw training pixels (baseline) | — | 97.46% | 0.9701 |

| Step | Time (s) |
|---|---|
| diffusion maps | 35.7 |
| kmeans | 3.1 |
| pso | 2.6 |
| one nn raw | 0.3 |
