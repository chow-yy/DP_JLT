# DP-JLT vs. GaussMix: differentially private linear regression

This document describes how DP-JLT (discrete-Gaussian JLT sketching) was compared with GaussMix
([arXiv 2505.24603](https://arxiv.org/abs/2505.24603), reference code
[omrilev1/GaussMix](https://github.com/omrilev1/GaussMix)) and the baselines that ship with the GaussMix code.
All five methods are run on the same data, with the same preprocessing, the same train/test split, the
same privacy budgets &epsilon; and the same sketch sizes `r_outer`, and are scored on the same held-out test set.

## 1. Methods compared

| Name in tables | Key in CSVs | Description | Depends on `r_outer`? |
|---|---|---|---|
| **DP-JLT** | `dp_jlt` | Discrete-Gaussian JLT sketch `Z` (`r_outer` x (d+1)) of `[X, y]`, then ordinary least squares on the sketch (`main.py --methods sketch --model_type linear`). | yes |
| **GaussMix** | `linear_mixing` | Gaussian mixing mechanism: `[X, y]` -> `S [X, y]` + Gaussian noise, noise calibrated by Renyi-DP, then least squares (`gaussmix_sketching.linear_mixing`). | yes |
| **Sheffet** | `sheffet` | Sheffet '17 (Algorithm 1) with its original noise calibration. | yes |
| **Sheffet-GM** | `sheffet_ours` | Sheffet's mechanism with the noise calibrated by GaussMix's Renyi-DP analysis (called `sheffet_ours` in the GaussMix code). | yes |
| **AdaSSP** | `adassp` | Wang '18 (adaptive sufficient-statistics perturbation). It uses no sketch, so its result does not change with `r_outer`. | no |

The GaussMix, Sheffet, Sheffet-GM and AdaSSP implementations are in `gaussmix_sketching.py`. They follow the
reference repository's code (see [Notes](#6-notes-and-limitations) for where the repository differs from the paper).

## 2. Datasets

| Dataset | n (total) | d (features) | n_train / n_test | Task | Preprocessing (`utils.data_preprocess`) |
|---|--:|--:|--:|---|---|
| Tecator (`tecator`) | 215 | 100 | 172 / 43 | regression | scale X by the max training-row norm, scale y by max&#124;y&#124;; no clipping |
| Crime (`crime`) | 822 | 99 | 657 / 165 | regression | features come pre-standardized (whole dataset, before the split); y scaled by max&#124;y&#124;; no clipping |
| Synthetic Gaussian (`synthetic_gaussian`) | 10240 | 1024 | 8192 / 2048 | regression | none (as generated; targets clipped to [-1, 1] at generation, see 2.1) |
| Synthetic MLP (`synthetic_mlp`) | 10240 | 1024 | 8192 / 2048 | regression | none (as generated; targets clipped to [-1, 1] at generation, see 2.1) |
| California Housing (`california_housing`) | 20640 | 8 | 16512 / 4128 | regression | scale X so the max training-row norm is 1 (same factor for test), scale y by max&#124;y_train&#124;; no standardization, no clipping |
| Wine White (`wine_white`) | 4898 | 11 | 3918 / 980 | regression (integer quality score 3-9, run with `--task regression`) | scale X so the max training-row norm is 1 (same factor for test), scale y by max&#124;y_train&#124;; no standardization, no clipping |
| Superconductivity (`superconductivity`) | 21263 | 81 | 17010 / 4253 | regression | scale X so the max training-row norm is 1 (same factor for test), scale y by max&#124;y_train&#124;; no standardization, no clipping |

`n_train = int(0.8 n)`. The split uses `--split_seed 42` and is identical for all methods and trials.
### Preprocessing (`utils.data_preprocess`)

All runs use `--row_norm_bound 1` (the "clip" in the result file names). The train/test split is a random permutation with seed 42, 80% / 20%,
done *before* any scaling, and all scaling constants are computed on the training part only. Each dataset name has its own branch:

* **Tecator, California Housing, Wine White, Superconductivity** (same recipe):
  1. X is divided by one global factor, `max_i ||x_i|| / row_norm_bound` over the training rows, so the largest training row has norm 1. Test features use the same factor.
     This is a single global rescaling, not a per-row normalization and not a per-feature standardization (features are not centred).
  2. y is divided by `max|y_train|` (same factor for test). y is not centred.
  3. The training matrix `A = [X | y]` is formed with **no clipping**. Because `||x|| <= 1` and `|y| <= 1` for training rows, `||[x | y]|| <= sqrt(2)`.
* **Crime:** the features are pre-standardized when the dataset was built (using the whole dataset, before the split; samples were also filtered with z &ge; 0.1).
  Only y is divided by `max|y_train|`. No feature scaling, no clipping.
* **Synthetic Gaussian and Synthetic MLP:** no scaling of any kind, no clipping (see 2.1). Their feature rows are **not** normalized to norm 1.
* The `utils.py` default branch (feature standardization, target standardization and row-wise clipping to `row_norm_bound`) is **not used** by any dataset in this report.

For all datasets the test MSE is computed on the test features and test targets after the same scaling as the training data. Wine quality is an integer 3-9,
so it needs `--task regression`; otherwise `load_dataset` auto-detects a multiclass task.

### 2.1 The synthetic datasets

Both are generated inside `utils.load_dataset` (no data files), with n = 2<sup>13</sup> + 2<sup>11</sup> = 10,240 samples, d = 1024 features and
n_train = 8,192 / n_test = 2,048. Targets are clipped to [-1, 1], and rows are randomly permuted.

* **Synthetic Gaussian** (low-rank Gaussian features, linear target)
  1. Draw a ground-truth vector `w*` from N(0, I) and normalize it to unit length.
  2. Draw a random 1024 x 102 matrix, take an orthonormal basis `Q` of its column space (QR), keep the first `rank = int(1024 / 120) = 8` columns `P`,
     and set the covariance `Sigma = P P^T` (the projector onto a random 8-dimensional subspace).
  3. Features `x ~ N(0, Sigma)`, so every row lies in an 8-dimensional subspace of R<sup>1024</sup> (the feature matrix has rank 8) and `E||x||^2 = 8`.
  4. Target `y = x^T w* + z` with `z ~ Uniform(-0.1, 0.1)` (noise variance 0.01/3), then clipped to [-1, 1].
  
  Because X has rank 8 while d = 1024, ordinary least squares on the full data is under-determined; this dataset mimics a high-dimensional problem with
  low intrinsic dimension.
* **Synthetic MLP** (features from a random 3-layer network, linear read-out)
  1. Draw 2-dimensional inputs `u` with i.i.d. lognormal(mean 1, sigma 1) entries.
  2. Pass them through three fully connected layers of width 1024 with sigmoid activations. Weights are i.i.d. N(0, 1) and biases are 0.001 x N(0, 1).
  3. The features are the last hidden layer (1024 values in (0, 1) per sample).
  4. Target: a linear read-out of those features with a random unit-norm vector `theta/||theta||` plus a small bias, plus Gaussian noise N(0, 0.1<sup>2</sup>), clipped to [-1, 1].
  
  Features are dependent and strongly correlated because they are all functions of a 2-dimensional input, and they are not centred (all positive).
* **Randomness of the data.** The MLP generator uses a fixed seed (`default_rng(42)`), so every run sees the same dataset. The Gaussian generator in the
  `utils.py` that I was given draws from the global NumPy random state without setting a seed (`np.random.randn`, `np.random.multivariate_normal`, ...) and the seed is only fixed
  later, inside `data_preprocess`. Unless the global state is seeded elsewhere (for example in the job scripts or in another version of `main.py`), a
  **different Synthetic Gaussian dataset is generated by every run**, i.e. for every seed, &epsilon; and `r_outer`, in both the DP-JLT and GaussMix runs. In that case the standard errors for
  Synthetic Gaussian include data randomness, and cells are not evaluated on exactly the same data. I did not verify which applies to the reported runs.

Sketch sizes (`r_outer`) per dataset. The grids contain `r_outer = 2.5 d`, the ratio used in the GaussMix paper,
plus smaller and larger sizes:

| Dataset | d | r_outer values (r_outer / d) |
|---|--:|---|
| Tecator | 100 | 22 (0.22), 43 (0.43), 86 (0.86), 172 (1.7), 200 (2), 250 (2.5) |
| Crime | 99 | 25 (0.25), 50 (0.51), 99 (1), 200 (2), 248 (2.5) |
| Synthetic Gaussian | 1024 | 1024 (1), 2048 (2), 2560 (2.5), 4096 (4), 8192 (8) |
| Synthetic MLP | 1024 | 1024 (1), 2048 (2), 2560 (2.5), 4096 (4), 8192 (8) |
| California Housing | 8 | 20 (2.5), 80 (10), 2580 (3.2e+02), 5160 (6.4e+02), 10320 (1.3e+03) |
| Wine White | 11 | 28 (2.5), 110 (10), 612 (56), 1225 (1.1e+02), 2449 (2.2e+02) |
| Superconductivity | 81 | 203 (2.5), 810 (10), 2658 (33), 5316 (66), 10632 (1.3e+02) |

## 3. Experimental setup

* **Privacy budgets:** &epsilon; in {0.25, 0.5, 1, 2, 4, 8}.
* **Trials:** 20 independent runs per (dataset, method, &epsilon;, `r_outer`) cell, seeds 0-19. The seed controls the
  mechanism's randomness (sketch matrix and noise); the train/test split is fixed. This gives 600-720 DP-JLT runs and
  2,400-2,880 GaussMix-family rows per dataset .
* **&delta;:** every method has total &delta; = 10<sup>-6</sup> at every &epsilon;.

| &epsilon; | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
|---|--:|--:|--:|--:|--:|--:|
| DP-JLT &delta;<sub>conv</sub> = &delta;<sub>samp</sub> = 10<sup>-6</sup> / (2 + e<sup>&epsilon;</sup>) | 3.05e-07 | 2.74e-07 | 2.12e-07 | 1.07e-07 | 1.77e-08 | 3.35e-10 |
| &delta; for every method (total &delta;<sub>DP</sub>) | 1.00e-06 | 1.00e-06 | 1.00e-06 | 1.00e-06 | 1.00e-06 | 1.00e-06 |

  DP-JLT is run with `delta_conv = delta_samp = 10^-6 / (2 + e^eps)`, chosen per &epsilon; so that
  &delta;<sub>DP</sub> = &delta;<sub>conv</sub> + (1 + e<sup>&epsilon;</sup>) &delta;<sub>samp</sub> = 10<sup>-6</sup>.
  GaussMix, Sheffet, Sheffet-GM and AdaSSP use `--delta 1e-6`. I checked this against the result files: the GaussMix `sigma` on Tecator
  (`r_outer` = 250, &epsilon; = 0.25, 1, 8) is reproduced to 8 digits with &delta; = 10<sup>-6</sup>, and the DP-JLT `sketch_lambda` is reproduced
  by `find_min_lambda` with the &delta;<sub>conv</sub> = &delta;<sub>samp</sub> above, which returns &delta;<sub>DP</sub> = 10<sup>-6</sup>.
* **DP-JLT sampler:** `--ell 25`, default sampler (`paper`), `--model_type linear` (scikit-learn `LinearRegression`,
  **with** intercept). The sketch parameter &lambda; is found by `find_min_lambda` for each (&epsilon;, `r_outer`) and is stored in
  the `sketch_lambda` column of the DP-JLT CSVs.
* **GaussMix family:** least squares **without** intercept (as in the reference code). Features are rescaled by the maximum
  training-row norm and `C_max = max|y_train|`; the learned coefficients are mapped back so that predictions are on the same scale
  as DP-JLT's. AdaSSP uses the paper's formula for the private smallest-eigenvalue estimate (`--adassp_variant paper`) and failure
  probability 10<sup>-10</sup>.
* **Parallelism:** each trial (seed) runs as its own worker; this does not change any result.

## 4. Evaluation metric

* **Test MSE** (primary): mean squared error of the predictions on the held-out 20% test set, `mean((X_test theta - y_test)^2)`,
  on the preprocessed target scale: `y / max|y_train|` for Tecator, Crime, California Housing, Wine White and Superconductivity;
  raw `y` clipped to [-1, 1] for the synthetic datasets. Values are therefore comparable across methods
  within a dataset, not across datasets.
* **Aggregation:** the tables show the **mean over the 20 trials**. In the plots the points are these means and the error bars
  are **&plusmn; 1 standard error** of the mean (std / sqrt(20)). The standard deviations are in
  `tables/test_mse_summary_long.csv`.
* The per-trial CSVs also contain `train_mse`. It is not used here (the plots and tables report held-out error only). It is on the same target scale as test MSE.
* There is no accuracy metric because all datasets here are regression (the `accuracy` column is empty).

## 5. Results

### 5.1 Summary

For each (dataset, &epsilon;, `r_outer`) cell, the method with the lowest mean test MSE "wins". There are
216 cells in total (6 &epsilon; values x 5-6 `r_outer` values x 7 datasets).

| Dataset | cells | DP-JLT | GaussMix | Sheffet | Sheffet-GM | AdaSSP |
|---|--:|--:|--:|--:|--:|--:|
| Tecator | 36 | 18 | 18 | 0 | 0 | 0 |
| Crime | 30 | 11 | 11 | 0 | 2 | 6 |
| Synthetic Gaussian | 30 | 24 | 0 | 0 | 0 | 6 |
| Synthetic MLP | 30 | 24 | 0 | 0 | 0 | 6 |
| California Housing | 30 | 3 | 5 | 0 | 5 | 17 |
| Wine White | 30 | 17 | 3 | 0 | 5 | 5 |
| Superconductivity | 30 | 24 | 5 | 0 | 1 | 0 |
| **All** | **216** | **121** | **42** | **0** | **13** | **40** |

By sketch size relative to the number of features:

| Regime | cells | DP-JLT | GaussMix | Sheffet | Sheffet-GM | AdaSSP |
|---|--:|--:|--:|--:|--:|--:|
| r_outer / d < 1.5 | 48 | 0 | 29 | 0 | 1 | 18 |
| 1.5 &le; r_outer / d < 5 | 84 | 65 | 5 | 0 | 12 | 2 |
| r_outer / d &ge; 5 | 84 | 56 | 8 | 0 | 0 | 20 |

What the tables and plots show:

* **DP-JLT wins the most cells overall (121 of 216)** and is the best method on Superconductivity (24 of 30 cells), Synthetic Gaussian and Synthetic MLP
  (24 of 30 each; AdaSSP wins the other 6, those with `r_outer` = d), and Wine White (17 of 30). It never wins at `r_outer` < 1.5 d. On Tecator it ties GaussMix
  (18 cells each: GaussMix wins every cell with `r_outer` &le; 86 and DP-JLT every cell with `r_outer` &ge; 172), and on Crime they tie as well (11 each).
  On California Housing it wins only 3 of 30 cells. In the best-over-`r_outer` comparison of 5.2 it is lowest on Tecator, Crime, Synthetic Gaussian,
  Synthetic MLP and Superconductivity at both &epsilon; = 1 and &epsilon; = 8, and on Wine White at &epsilon; = 8. The margin is large on the synthetic datasets, Crime and Tecator at &epsilon; = 1,
  and small on Superconductivity (0.0316 vs 0.0327 for GaussMix at &epsilon; = 1; 0.0270 vs 0.0274 at &epsilon; = 8).
* **GaussMix, Sheffet and Sheffet-GM prefer small sketches.** Their noise variance grows with `r_outer`
  at fixed (&epsilon;, &delta;), so their test MSE usually rises as `r_outer` grows (for example Wine White at &epsilon; = 1: GaussMix 0.076 at
  `r_outer` = 28 and 0.217 at 2449; Superconductivity: 0.033 at 203 and 0.046 at 10632). For `r_outer` / d < 1.5, GaussMix has the lowest mean in 29 of 48 cells,
  AdaSSP in 18 and Sheffet-GM in 1.
  DP-JLT is the opposite: it does poorly at small `r_outer` (test MSE 0.43-1.5 on Wine White at `r_outer` = 28, and 6.1-20.4 on California Housing at
  `r_outer` = 20, against 0.055-0.16 and 0.14-0.20 for GaussMix at the same sizes) and is best at moderate-to-large sizes (see 5.2). The cause is not investigated here.
* **On the low-dimensional datasets (California Housing, Wine White) small sketches and AdaSSP are very competitive.** On California Housing,
  AdaSSP wins 17 of 30 cells (all 12 with `r_outer` &ge; 5160, plus 3 at 2580 and 2 small ones), Sheffet-GM wins the 5 cells at `r_outer` = 20 and GaussMix those at 80. At &epsilon; = 1 the best Sheffet-GM result (0.153 at `r_outer` = 20) is lower than
  DP-JLT's best (0.174, at `r_outer` = 2580); at &epsilon; = 8 AdaSSP (0.1302) is lowest, ahead of GaussMix (0.1310), Sheffet-GM (0.1324) and DP-JLT (0.1328). On Wine White at &epsilon; = 8 the best values of
  DP-JLT, Sheffet-GM, AdaSSP and GaussMix are within 1% of each other (0.0528, 0.0529, 0.0529, 0.0533).
* **When `r_outer` equals d the sketched least-squares problem is square and the sketching methods become unstable** (Crime `r_outer` = 99, Synthetic `r_outer` = 1024).
  Means are large and noisy there, and not monotone in &epsilon;: for example Crime at `r_outer` = 99 has Sheffet mean 4.9x10<sup>5</sup> and GaussMix mean 3.7x10<sup>3</sup> at &epsilon; = 4;
  on the synthetic datasets, `r_outer` = 1024 gives sketching-method means from about 0.5 to 160. AdaSSP is unaffected and wins these cells.
* **Sheffet (original calibration) never wins a cell.** The GaussMix-calibrated version (Sheffet-GM) has a lower mean than the
  original in 206 of 216 cells. The 10 exceptions are 8 Synthetic cells and 1 Crime cell with `r_outer` = d (the unstable regime), plus one Tecator cell
  (&epsilon; = 0.25, `r_outer` = 172) where the two differ by 0.0001.

### 5.2 Best test MSE over `r_outer`

Lowest mean test MSE each method reaches over the `r_outer` grid, with the `r_outer` that achieved it in parentheses (AdaSSP is
independent of `r_outer`). **This picks `r_outer` using the test set**, so it is optimistic and is meant only to show the best case of each method.
Bold = lowest in the row.

**&epsilon; = 1**

| Dataset | DP-JLT | GaussMix | Sheffet | Sheffet-GM | AdaSSP |
|---|--:|--:|--:|--:|--:|
| Tecator | **0.0635 (172)** | 0.0938 (200) | 0.112 (172) | 0.101 (172) | 0.134 |
| Crime | **0.118 (248)** | 0.19 (50) | 0.201 (200) | 0.195 (200) | 0.208 |
| Synthetic Gaussian | **0.00339 (8192)** | 0.00809 (2048) | 0.0116 (2048) | 0.00799 (2048) | 0.0134 |
| Synthetic MLP | **0.00905 (8192)** | 0.0561 (2048) | 0.0753 (2048) | 0.0565 (2048) | 0.106 |
| California Housing | 0.174 (2580) | 0.162 (20) | 0.177 (20) | **0.153 (20)** | 0.176 |
| Wine White | 0.0731 (612) | 0.0763 (28) | 0.108 (28) | **0.0696 (28)** | 0.109 |
| Superconductivity | **0.0316 (810)** | 0.0327 (203) | 0.0369 (203) | 0.0331 (203) | 0.039 |

**&epsilon; = 8**

| Dataset | DP-JLT | GaussMix | Sheffet | Sheffet-GM | AdaSSP |
|---|--:|--:|--:|--:|--:|
| Tecator | **0.0482 (250)** | 0.0503 (200) | 0.0554 (172) | 0.0527 (200) | 0.0705 |
| Crime | **0.0957 (248)** | 0.132 (200) | 0.153 (200) | 0.139 (200) | 0.171 |
| Synthetic Gaussian | **0.00332 (8192)** | 0.00383 (2048) | 0.00503 (2048) | 0.00387 (2048) | 0.00684 |
| Synthetic MLP | **0.00824 (8192)** | 0.0217 (2048) | 0.027 (2048) | 0.0224 (2048) | 0.0389 |
| California Housing | 0.133 (2580) | 0.131 (80) | 0.139 (80) | 0.132 (80) | **0.13** |
| Wine White | **0.0528 (1225)** | 0.0533 (110) | 0.0557 (28) | 0.0529 (28) | 0.0529 |
| Superconductivity | **0.027 (810)** | 0.0274 (203) | 0.0289 (203) | 0.028 (203) | 0.0293 |

### 5.3 Test MSE tables

Rows are &epsilon;. Columns are grouped by `r_outer`, with the five methods under each. Values are the mean test MSE over
20 trials (3 significant digits); **bold** marks the lowest value in each (&epsilon;, `r_outer`) group.
The same numbers are in `tables/<dataset>_test_mse_mean.csv`.


#### Tecator  (d = 100)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 22</th>
<th colspan="5">r_outer = 43</th>
<th colspan="5">r_outer = 86</th>
<th colspan="5">r_outer = 172</th>
<th colspan="5">r_outer = 200</th>
<th colspan="5">r_outer = 250</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>0.384</td>
<td><b>0.136</b></td>
<td>0.153</td>
<td>0.142</td>
<td>0.151</td>
<td>0.322</td>
<td><b>0.132</b></td>
<td>0.151</td>
<td>0.146</td>
<td>0.151</td>
<td>0.199</td>
<td><b>0.141</b></td>
<td>0.193</td>
<td>0.155</td>
<td>0.151</td>
<td><b>0.104</b></td>
<td>0.153</td>
<td>0.139</td>
<td>0.139</td>
<td>0.151</td>
<td><b>0.108</b></td>
<td>0.131</td>
<td>0.155</td>
<td>0.14</td>
<td>0.151</td>
<td><b>0.119</b></td>
<td>0.14</td>
<td>0.18</td>
<td>0.139</td>
<td>0.151</td>
</tr>
<tr><td><b>0.5</b></td>
<td>0.281</td>
<td><b>0.125</b></td>
<td>0.147</td>
<td>0.132</td>
<td>0.145</td>
<td>0.208</td>
<td><b>0.119</b></td>
<td>0.144</td>
<td>0.134</td>
<td>0.145</td>
<td>0.136</td>
<td><b>0.12</b></td>
<td>0.184</td>
<td>0.142</td>
<td>0.145</td>
<td><b>0.0811</b></td>
<td>0.136</td>
<td>0.129</td>
<td>0.123</td>
<td>0.145</td>
<td><b>0.0834</b></td>
<td>0.115</td>
<td>0.144</td>
<td>0.123</td>
<td>0.145</td>
<td><b>0.0908</b></td>
<td>0.125</td>
<td>0.171</td>
<td>0.125</td>
<td>0.145</td>
</tr>
<tr><td><b>1</b></td>
<td>0.197</td>
<td><b>0.109</b></td>
<td>0.136</td>
<td>0.118</td>
<td>0.134</td>
<td>0.137</td>
<td><b>0.101</b></td>
<td>0.133</td>
<td>0.116</td>
<td>0.134</td>
<td>0.0994</td>
<td><b>0.0979</b></td>
<td>0.167</td>
<td>0.126</td>
<td>0.134</td>
<td><b>0.0635</b></td>
<td>0.113</td>
<td>0.112</td>
<td>0.101</td>
<td>0.134</td>
<td><b>0.0645</b></td>
<td>0.0938</td>
<td>0.127</td>
<td>0.102</td>
<td>0.134</td>
<td><b>0.0683</b></td>
<td>0.102</td>
<td>0.154</td>
<td>0.105</td>
<td>0.134</td>
</tr>
<tr><td><b>2</b></td>
<td>0.135</td>
<td><b>0.0899</b></td>
<td>0.119</td>
<td>0.099</td>
<td>0.117</td>
<td>0.0965</td>
<td><b>0.0802</b></td>
<td>0.115</td>
<td>0.0929</td>
<td>0.117</td>
<td>0.0802</td>
<td><b>0.0777</b></td>
<td>0.14</td>
<td>0.104</td>
<td>0.117</td>
<td><b>0.0539</b></td>
<td>0.087</td>
<td>0.0909</td>
<td>0.0794</td>
<td>0.117</td>
<td><b>0.0538</b></td>
<td>0.0727</td>
<td>0.103</td>
<td>0.0794</td>
<td>0.117</td>
<td><b>0.0551</b></td>
<td>0.0787</td>
<td>0.127</td>
<td>0.0831</td>
<td>0.117</td>
</tr>
<tr><td><b>4</b></td>
<td>0.097</td>
<td><b>0.0714</b></td>
<td>0.0957</td>
<td>0.0799</td>
<td>0.0935</td>
<td>0.0767</td>
<td><b>0.063</b></td>
<td>0.0923</td>
<td>0.0719</td>
<td>0.0935</td>
<td>0.071</td>
<td><b>0.0634</b></td>
<td>0.11</td>
<td>0.0838</td>
<td>0.0935</td>
<td><b>0.0503</b></td>
<td>0.0662</td>
<td>0.0697</td>
<td>0.0626</td>
<td>0.0935</td>
<td><b>0.0498</b></td>
<td>0.0575</td>
<td>0.0787</td>
<td>0.0622</td>
<td>0.0935</td>
<td><b>0.0497</b></td>
<td>0.0605</td>
<td>0.0955</td>
<td>0.0644</td>
<td>0.0935</td>
</tr>
<tr><td><b>8</b></td>
<td>0.0784</td>
<td><b>0.0587</b></td>
<td>0.0726</td>
<td>0.0651</td>
<td>0.0705</td>
<td>0.0678</td>
<td><b>0.0532</b></td>
<td>0.0708</td>
<td>0.058</td>
<td>0.0705</td>
<td>0.0669</td>
<td><b>0.056</b></td>
<td>0.0843</td>
<td>0.0699</td>
<td>0.0705</td>
<td><b>0.0494</b></td>
<td>0.0543</td>
<td>0.0554</td>
<td>0.0532</td>
<td>0.0705</td>
<td><b>0.0489</b></td>
<td>0.0503</td>
<td>0.0603</td>
<td>0.0527</td>
<td>0.0705</td>
<td><b>0.0482</b></td>
<td>0.0511</td>
<td>0.0684</td>
<td>0.0534</td>
<td>0.0705</td>
</tr>
</tbody>
</table>


#### Crime  (d = 99)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 25</th>
<th colspan="5">r_outer = 50</th>
<th colspan="5">r_outer = 99</th>
<th colspan="5">r_outer = 200</th>
<th colspan="5">r_outer = 248</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>0.657</td>
<td>0.213</td>
<td>0.216</td>
<td><b>0.212</b></td>
<td>0.214</td>
<td>0.467</td>
<td><b>0.205</b></td>
<td>0.218</td>
<td>0.21</td>
<td>0.214</td>
<td>16.5</td>
<td>4.76</td>
<td>6.7</td>
<td>2.5</td>
<td><b>0.214</b></td>
<td>0.225</td>
<td>0.211</td>
<td>0.211</td>
<td><b>0.209</b></td>
<td>0.214</td>
<td><b>0.171</b></td>
<td>0.208</td>
<td>0.214</td>
<td>0.211</td>
<td>0.214</td>
</tr>
<tr><td><b>0.5</b></td>
<td>0.499</td>
<td><b>0.209</b></td>
<td>0.214</td>
<td>0.209</td>
<td>0.212</td>
<td>0.356</td>
<td><b>0.2</b></td>
<td>0.215</td>
<td>0.206</td>
<td>0.212</td>
<td>12.5</td>
<td>4.23</td>
<td>3.32</td>
<td>1.87</td>
<td><b>0.212</b></td>
<td><b>0.179</b></td>
<td>0.205</td>
<td>0.207</td>
<td>0.204</td>
<td>0.212</td>
<td><b>0.139</b></td>
<td>0.203</td>
<td>0.211</td>
<td>0.205</td>
<td>0.212</td>
</tr>
<tr><td><b>1</b></td>
<td>0.415</td>
<td><b>0.202</b></td>
<td>0.211</td>
<td>0.204</td>
<td>0.208</td>
<td>0.295</td>
<td><b>0.19</b></td>
<td>0.21</td>
<td>0.199</td>
<td>0.208</td>
<td>9.89</td>
<td>4.13</td>
<td>25.4</td>
<td>2.06</td>
<td><b>0.208</b></td>
<td><b>0.149</b></td>
<td>0.195</td>
<td>0.201</td>
<td>0.195</td>
<td>0.208</td>
<td><b>0.118</b></td>
<td>0.193</td>
<td>0.206</td>
<td>0.196</td>
<td>0.208</td>
</tr>
<tr><td><b>2</b></td>
<td>0.371</td>
<td><b>0.191</b></td>
<td>0.205</td>
<td>0.196</td>
<td>0.202</td>
<td>0.264</td>
<td><b>0.176</b></td>
<td>0.201</td>
<td>0.187</td>
<td>0.202</td>
<td>8.3</td>
<td>12.4</td>
<td>18.3</td>
<td>5.16</td>
<td><b>0.202</b></td>
<td><b>0.131</b></td>
<td>0.178</td>
<td>0.191</td>
<td>0.18</td>
<td>0.202</td>
<td><b>0.105</b></td>
<td>0.177</td>
<td>0.196</td>
<td>0.182</td>
<td>0.202</td>
</tr>
<tr><td><b>4</b></td>
<td>0.347</td>
<td><b>0.174</b></td>
<td>0.194</td>
<td>0.184</td>
<td>0.19</td>
<td>0.251</td>
<td><b>0.158</b></td>
<td>0.186</td>
<td>0.171</td>
<td>0.19</td>
<td>7.42</td>
<td>3.73e3</td>
<td>4.94e5</td>
<td>81.9</td>
<td><b>0.19</b></td>
<td><b>0.121</b></td>
<td>0.156</td>
<td>0.175</td>
<td>0.161</td>
<td>0.19</td>
<td><b>0.0986</b></td>
<td>0.157</td>
<td>0.18</td>
<td>0.162</td>
<td>0.19</td>
</tr>
<tr><td><b>8</b></td>
<td>0.333</td>
<td><b>0.155</b></td>
<td>0.177</td>
<td>0.169</td>
<td>0.171</td>
<td>0.247</td>
<td><b>0.139</b></td>
<td>0.165</td>
<td>0.151</td>
<td>0.171</td>
<td>6.96</td>
<td>1.31e3</td>
<td>22.3</td>
<td>2.96e3</td>
<td><b>0.171</b></td>
<td><b>0.117</b></td>
<td>0.132</td>
<td>0.153</td>
<td>0.139</td>
<td>0.171</td>
<td><b>0.0957</b></td>
<td>0.134</td>
<td>0.158</td>
<td>0.139</td>
<td>0.171</td>
</tr>
</tbody>
</table>


#### Synthetic Gaussian  (d = 1024)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 1024</th>
<th colspan="5">r_outer = 2048</th>
<th colspan="5">r_outer = 2560</th>
<th colspan="5">r_outer = 4096</th>
<th colspan="5">r_outer = 8192</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>29.1</td>
<td>7.69</td>
<td>56.9</td>
<td>29</td>
<td><b>0.0151</b></td>
<td><b>0.00434</b></td>
<td>0.0123</td>
<td>0.0144</td>
<td>0.0125</td>
<td>0.0151</td>
<td><b>0.00407</b></td>
<td>0.0131</td>
<td>0.0147</td>
<td>0.0125</td>
<td>0.0151</td>
<td><b>0.00371</b></td>
<td>0.0135</td>
<td>0.0146</td>
<td>0.0128</td>
<td>0.0151</td>
<td><b>0.00362</b></td>
<td>0.0142</td>
<td>0.015</td>
<td>0.0137</td>
<td>0.0151</td>
</tr>
<tr><td><b>0.5</b></td>
<td>16.7</td>
<td>2.56</td>
<td>5.6</td>
<td>1.4</td>
<td><b>0.0145</b></td>
<td><b>0.00392</b></td>
<td>0.0104</td>
<td>0.0133</td>
<td>0.0104</td>
<td>0.0145</td>
<td><b>0.00371</b></td>
<td>0.0113</td>
<td>0.0136</td>
<td>0.0105</td>
<td>0.0145</td>
<td><b>0.00354</b></td>
<td>0.0119</td>
<td>0.0138</td>
<td>0.011</td>
<td>0.0145</td>
<td><b>0.00345</b></td>
<td>0.0129</td>
<td>0.0144</td>
<td>0.0122</td>
<td>0.0145</td>
</tr>
<tr><td><b>1</b></td>
<td>10.6</td>
<td>112</td>
<td>2.57</td>
<td>160</td>
<td><b>0.0134</b></td>
<td><b>0.00368</b></td>
<td>0.00809</td>
<td>0.0116</td>
<td>0.00799</td>
<td>0.0134</td>
<td><b>0.00353</b></td>
<td>0.0089</td>
<td>0.012</td>
<td>0.00821</td>
<td>0.0134</td>
<td><b>0.00345</b></td>
<td>0.00964</td>
<td>0.0123</td>
<td>0.00878</td>
<td>0.0134</td>
<td><b>0.00339</b></td>
<td>0.0109</td>
<td>0.0132</td>
<td>0.0101</td>
<td>0.0134</td>
</tr>
<tr><td><b>2</b></td>
<td>5.5</td>
<td>1.55</td>
<td>2.26</td>
<td>4.43</td>
<td><b>0.0116</b></td>
<td><b>0.0035</b></td>
<td>0.00596</td>
<td>0.00927</td>
<td>0.0059</td>
<td>0.0116</td>
<td><b>0.00343</b></td>
<td>0.00655</td>
<td>0.00964</td>
<td>0.0061</td>
<td>0.0116</td>
<td><b>0.0034</b></td>
<td>0.00721</td>
<td>0.0102</td>
<td>0.00656</td>
<td>0.0116</td>
<td><b>0.00338</b></td>
<td>0.00845</td>
<td>0.0114</td>
<td>0.00781</td>
<td>0.0116</td>
</tr>
<tr><td><b>4</b></td>
<td>4.73</td>
<td>0.51</td>
<td>3.65</td>
<td>24.4</td>
<td><b>0.0093</b></td>
<td><b>0.00342</b></td>
<td>0.00453</td>
<td>0.00685</td>
<td>0.00454</td>
<td>0.0093</td>
<td><b>0.00341</b></td>
<td>0.00485</td>
<td>0.00713</td>
<td>0.00465</td>
<td>0.0093</td>
<td><b>0.00338</b></td>
<td>0.00527</td>
<td>0.00775</td>
<td>0.00492</td>
<td>0.0093</td>
<td><b>0.00337</b></td>
<td>0.00617</td>
<td>0.00898</td>
<td>0.00577</td>
<td>0.0093</td>
</tr>
<tr><td><b>8</b></td>
<td>2.69</td>
<td>0.954</td>
<td>2.37</td>
<td>10.7</td>
<td><b>0.00684</b></td>
<td><b>0.00341</b></td>
<td>0.00383</td>
<td>0.00503</td>
<td>0.00387</td>
<td>0.00684</td>
<td><b>0.00339</b></td>
<td>0.00396</td>
<td>0.00516</td>
<td>0.0039</td>
<td>0.00684</td>
<td><b>0.00338</b></td>
<td>0.00415</td>
<td>0.00562</td>
<td>0.00402</td>
<td>0.00684</td>
<td><b>0.00332</b></td>
<td>0.00462</td>
<td>0.00657</td>
<td>0.00447</td>
<td>0.00684</td>
</tr>
</tbody>
</table>


#### Synthetic MLP  (d = 1024)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 1024</th>
<th colspan="5">r_outer = 2048</th>
<th colspan="5">r_outer = 2560</th>
<th colspan="5">r_outer = 4096</th>
<th colspan="5">r_outer = 8192</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>4.09</td>
<td>3.26</td>
<td>54</td>
<td>50.4</td>
<td><b>0.224</b></td>
<td><b>0.0138</b></td>
<td>0.103</td>
<td>0.152</td>
<td>0.103</td>
<td>0.224</td>
<td><b>0.0124</b></td>
<td>0.108</td>
<td>0.155</td>
<td>0.11</td>
<td>0.224</td>
<td><b>0.0111</b></td>
<td>0.122</td>
<td>0.18</td>
<td>0.124</td>
<td>0.224</td>
<td><b>0.0104</b></td>
<td>0.147</td>
<td>0.214</td>
<td>0.145</td>
<td>0.224</td>
</tr>
<tr><td><b>0.5</b></td>
<td>3.05</td>
<td>2.79</td>
<td>2.48</td>
<td>36.2</td>
<td><b>0.153</b></td>
<td><b>0.0121</b></td>
<td>0.0762</td>
<td>0.105</td>
<td>0.0764</td>
<td>0.153</td>
<td><b>0.011</b></td>
<td>0.0792</td>
<td>0.107</td>
<td>0.0809</td>
<td>0.153</td>
<td><b>0.0101</b></td>
<td>0.0884</td>
<td>0.123</td>
<td>0.09</td>
<td>0.153</td>
<td><b>0.00962</b></td>
<td>0.104</td>
<td>0.146</td>
<td>0.104</td>
<td>0.153</td>
</tr>
<tr><td><b>1</b></td>
<td>2.39</td>
<td>17.3</td>
<td>4.76</td>
<td>66.9</td>
<td><b>0.106</b></td>
<td><b>0.011</b></td>
<td>0.0561</td>
<td>0.0753</td>
<td>0.0565</td>
<td>0.106</td>
<td><b>0.0102</b></td>
<td>0.0583</td>
<td>0.0778</td>
<td>0.06</td>
<td>0.106</td>
<td><b>0.00941</b></td>
<td>0.0651</td>
<td>0.088</td>
<td>0.0667</td>
<td>0.106</td>
<td><b>0.00905</b></td>
<td>0.0761</td>
<td>0.102</td>
<td>0.0769</td>
<td>0.106</td>
</tr>
<tr><td><b>2</b></td>
<td>2.02</td>
<td>66.9</td>
<td>1.91</td>
<td>5.45</td>
<td><b>0.0769</b></td>
<td><b>0.0103</b></td>
<td>0.04</td>
<td>0.0542</td>
<td>0.0408</td>
<td>0.0769</td>
<td><b>0.00961</b></td>
<td>0.0417</td>
<td>0.0564</td>
<td>0.0434</td>
<td>0.0769</td>
<td><b>0.00899</b></td>
<td>0.0469</td>
<td>0.0639</td>
<td>0.0486</td>
<td>0.0769</td>
<td><b>0.00867</b></td>
<td>0.0555</td>
<td>0.0741</td>
<td>0.057</td>
<td>0.0769</td>
</tr>
<tr><td><b>4</b></td>
<td>1.5</td>
<td>2.25</td>
<td>17.1</td>
<td>15.1</td>
<td><b>0.0555</b></td>
<td><b>0.00993</b></td>
<td>0.0287</td>
<td>0.038</td>
<td>0.0296</td>
<td>0.0555</td>
<td><b>0.00931</b></td>
<td>0.0299</td>
<td>0.0396</td>
<td>0.0314</td>
<td>0.0555</td>
<td><b>0.00874</b></td>
<td>0.0332</td>
<td>0.0453</td>
<td>0.0348</td>
<td>0.0555</td>
<td><b>0.00844</b></td>
<td>0.0394</td>
<td>0.0534</td>
<td>0.0412</td>
<td>0.0555</td>
</tr>
<tr><td><b>8</b></td>
<td>1.4</td>
<td>6.39</td>
<td>17.5</td>
<td>21.1</td>
<td><b>0.0389</b></td>
<td><b>0.00978</b></td>
<td>0.0217</td>
<td>0.027</td>
<td>0.0224</td>
<td>0.0389</td>
<td><b>0.00916</b></td>
<td>0.0224</td>
<td>0.028</td>
<td>0.0236</td>
<td>0.0389</td>
<td><b>0.00859</b></td>
<td>0.0244</td>
<td>0.0317</td>
<td>0.0257</td>
<td>0.0389</td>
<td><b>0.00824</b></td>
<td>0.0283</td>
<td>0.0374</td>
<td>0.0299</td>
<td>0.0389</td>
</tr>
</tbody>
</table>


#### California Housing  (d = 8)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 20</th>
<th colspan="5">r_outer = 80</th>
<th colspan="5">r_outer = 2580</th>
<th colspan="5">r_outer = 5160</th>
<th colspan="5">r_outer = 10320</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>20.4</td>
<td>0.198</td>
<td>0.206</td>
<td><b>0.19</b></td>
<td>0.209</td>
<td>0.769</td>
<td><b>0.201</b></td>
<td>0.219</td>
<td>0.203</td>
<td>0.209</td>
<td><b>0.204</b></td>
<td>0.219</td>
<td>0.223</td>
<td>0.22</td>
<td>0.209</td>
<td>0.211</td>
<td>0.222</td>
<td>0.224</td>
<td>0.222</td>
<td><b>0.209</b></td>
<td>0.217</td>
<td>0.223</td>
<td>0.224</td>
<td>0.223</td>
<td><b>0.209</b></td>
</tr>
<tr><td><b>0.5</b></td>
<td>18.3</td>
<td>0.18</td>
<td>0.194</td>
<td><b>0.173</b></td>
<td>0.195</td>
<td>0.689</td>
<td><b>0.186</b></td>
<td>0.211</td>
<td>0.189</td>
<td>0.195</td>
<td><b>0.191</b></td>
<td>0.215</td>
<td>0.221</td>
<td>0.215</td>
<td>0.195</td>
<td>0.201</td>
<td>0.218</td>
<td>0.222</td>
<td>0.218</td>
<td><b>0.195</b></td>
<td>0.209</td>
<td>0.22</td>
<td>0.223</td>
<td>0.22</td>
<td><b>0.195</b></td>
</tr>
<tr><td><b>1</b></td>
<td>16.6</td>
<td>0.162</td>
<td>0.177</td>
<td><b>0.153</b></td>
<td>0.176</td>
<td>0.447</td>
<td><b>0.167</b></td>
<td>0.196</td>
<td>0.171</td>
<td>0.176</td>
<td><b>0.174</b></td>
<td>0.206</td>
<td>0.216</td>
<td>0.207</td>
<td>0.176</td>
<td>0.186</td>
<td>0.211</td>
<td>0.218</td>
<td>0.212</td>
<td><b>0.176</b></td>
<td>0.196</td>
<td>0.215</td>
<td>0.22</td>
<td>0.215</td>
<td><b>0.176</b></td>
</tr>
<tr><td><b>2</b></td>
<td>15.4</td>
<td>0.15</td>
<td>0.16</td>
<td><b>0.139</b></td>
<td>0.155</td>
<td>0.373</td>
<td><b>0.149</b></td>
<td>0.176</td>
<td>0.153</td>
<td>0.155</td>
<td>0.156</td>
<td>0.192</td>
<td>0.207</td>
<td>0.194</td>
<td><b>0.155</b></td>
<td>0.168</td>
<td>0.2</td>
<td>0.211</td>
<td>0.201</td>
<td><b>0.155</b></td>
<td>0.179</td>
<td>0.207</td>
<td>0.215</td>
<td>0.207</td>
<td><b>0.155</b></td>
</tr>
<tr><td><b>4</b></td>
<td>12.4</td>
<td>0.145</td>
<td>0.149</td>
<td><b>0.135</b></td>
<td>0.139</td>
<td>0.355</td>
<td><b>0.137</b></td>
<td>0.154</td>
<td>0.14</td>
<td>0.139</td>
<td>0.142</td>
<td>0.174</td>
<td>0.193</td>
<td>0.177</td>
<td><b>0.139</b></td>
<td>0.151</td>
<td>0.184</td>
<td>0.199</td>
<td>0.186</td>
<td><b>0.139</b></td>
<td>0.162</td>
<td>0.193</td>
<td>0.205</td>
<td>0.195</td>
<td><b>0.139</b></td>
</tr>
<tr><td><b>8</b></td>
<td>6.05</td>
<td>0.143</td>
<td>0.145</td>
<td>0.135</td>
<td><b>0.13</b></td>
<td>0.343</td>
<td>0.131</td>
<td>0.139</td>
<td>0.132</td>
<td><b>0.13</b></td>
<td>0.133</td>
<td>0.155</td>
<td>0.173</td>
<td>0.158</td>
<td><b>0.13</b></td>
<td>0.139</td>
<td>0.165</td>
<td>0.182</td>
<td>0.168</td>
<td><b>0.13</b></td>
<td>0.147</td>
<td>0.175</td>
<td>0.191</td>
<td>0.178</td>
<td><b>0.13</b></td>
</tr>
</tbody>
</table>


#### Wine White  (d = 11)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 28</th>
<th colspan="5">r_outer = 110</th>
<th colspan="5">r_outer = 612</th>
<th colspan="5">r_outer = 1225</th>
<th colspan="5">r_outer = 2449</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>1.48</td>
<td>0.156</td>
<td>0.242</td>
<td><b>0.141</b></td>
<td>0.251</td>
<td><b>0.168</b></td>
<td>0.204</td>
<td>0.286</td>
<td>0.212</td>
<td>0.251</td>
<td><b>0.158</b></td>
<td>0.288</td>
<td>0.347</td>
<td>0.287</td>
<td>0.251</td>
<td><b>0.184</b></td>
<td>0.319</td>
<td>0.368</td>
<td>0.317</td>
<td>0.251</td>
<td><b>0.221</b></td>
<td>0.348</td>
<td>0.383</td>
<td>0.342</td>
<td>0.251</td>
</tr>
<tr><td><b>0.5</b></td>
<td>1.04</td>
<td>0.106</td>
<td>0.168</td>
<td><b>0.0948</b></td>
<td>0.173</td>
<td><b>0.119</b></td>
<td>0.135</td>
<td>0.21</td>
<td>0.144</td>
<td>0.173</td>
<td><b>0.103</b></td>
<td>0.214</td>
<td>0.289</td>
<td>0.215</td>
<td>0.173</td>
<td><b>0.121</b></td>
<td>0.252</td>
<td>0.319</td>
<td>0.252</td>
<td>0.173</td>
<td><b>0.15</b></td>
<td>0.29</td>
<td>0.343</td>
<td>0.285</td>
<td>0.173</td>
</tr>
<tr><td><b>1</b></td>
<td>0.685</td>
<td>0.0763</td>
<td>0.108</td>
<td><b>0.0696</b></td>
<td>0.109</td>
<td>0.0929</td>
<td><b>0.0892</b></td>
<td>0.139</td>
<td>0.0954</td>
<td>0.109</td>
<td><b>0.0731</b></td>
<td>0.143</td>
<td>0.213</td>
<td>0.146</td>
<td>0.109</td>
<td><b>0.0812</b></td>
<td>0.178</td>
<td>0.25</td>
<td>0.18</td>
<td>0.109</td>
<td><b>0.0984</b></td>
<td>0.217</td>
<td>0.283</td>
<td>0.215</td>
<td>0.109</td>
</tr>
<tr><td><b>2</b></td>
<td>0.517</td>
<td>0.0626</td>
<td>0.0748</td>
<td><b>0.0589</b></td>
<td>0.0732</td>
<td>0.08</td>
<td><b>0.066</b></td>
<td>0.0896</td>
<td>0.069</td>
<td>0.0732</td>
<td><b>0.0601</b></td>
<td>0.0919</td>
<td>0.14</td>
<td>0.0958</td>
<td>0.0732</td>
<td><b>0.0626</b></td>
<td>0.116</td>
<td>0.173</td>
<td>0.118</td>
<td>0.0732</td>
<td><b>0.0703</b></td>
<td>0.145</td>
<td>0.207</td>
<td>0.145</td>
<td>0.0732</td>
</tr>
<tr><td><b>4</b></td>
<td>0.469</td>
<td>0.0571</td>
<td>0.0608</td>
<td><b>0.0547</b></td>
<td>0.058</td>
<td>0.0732</td>
<td><b>0.0567</b></td>
<td>0.0653</td>
<td>0.0578</td>
<td>0.058</td>
<td><b>0.0551</b></td>
<td>0.066</td>
<td>0.0893</td>
<td>0.069</td>
<td>0.058</td>
<td><b>0.0555</b></td>
<td>0.0779</td>
<td>0.11</td>
<td>0.08</td>
<td>0.058</td>
<td>0.0585</td>
<td>0.0945</td>
<td>0.135</td>
<td>0.0956</td>
<td><b>0.058</b></td>
</tr>
<tr><td><b>8</b></td>
<td>0.427</td>
<td>0.0547</td>
<td>0.0557</td>
<td>0.0529</td>
<td><b>0.0529</b></td>
<td>0.069</td>
<td>0.0533</td>
<td>0.056</td>
<td>0.0536</td>
<td><b>0.0529</b></td>
<td>0.0529</td>
<td>0.0559</td>
<td>0.0644</td>
<td>0.0577</td>
<td><b>0.0529</b></td>
<td><b>0.0528</b></td>
<td>0.0608</td>
<td>0.0736</td>
<td>0.062</td>
<td>0.0529</td>
<td>0.054</td>
<td>0.0678</td>
<td>0.0863</td>
<td>0.0688</td>
<td><b>0.0529</b></td>
</tr>
</tbody>
</table>


#### Superconductivity  (d = 81)

<table>
<thead>
<tr><th rowspan="2">&epsilon;</th>
<th colspan="5">r_outer = 203</th>
<th colspan="5">r_outer = 810</th>
<th colspan="5">r_outer = 2658</th>
<th colspan="5">r_outer = 5316</th>
<th colspan="5">r_outer = 10632</th>
</tr>
<tr>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
<th>DP-JLT</th>
<th>GaussMix</th>
<th>Sheffet</th>
<th>Sheffet-GM</th>
<th>AdaSSP</th>
</tr>
</thead>
<tbody>
<tr><td><b>0.25</b></td>
<td>0.0706</td>
<td>0.0414</td>
<td>0.0488</td>
<td><b>0.0409</b></td>
<td>0.0513</td>
<td><b>0.0382</b></td>
<td>0.0462</td>
<td>0.0535</td>
<td>0.0463</td>
<td>0.0513</td>
<td><b>0.041</b></td>
<td>0.0517</td>
<td>0.058</td>
<td>0.0516</td>
<td>0.0513</td>
<td><b>0.0433</b></td>
<td>0.0547</td>
<td>0.0603</td>
<td>0.0548</td>
<td>0.0513</td>
<td><b>0.0459</b></td>
<td>0.058</td>
<td>0.0628</td>
<td>0.0574</td>
<td>0.0513</td>
</tr>
<tr><td><b>0.5</b></td>
<td>0.0621</td>
<td><b>0.0364</b></td>
<td>0.0423</td>
<td>0.0365</td>
<td>0.0448</td>
<td><b>0.0342</b></td>
<td>0.0404</td>
<td>0.0468</td>
<td>0.0406</td>
<td>0.0448</td>
<td><b>0.0361</b></td>
<td>0.0454</td>
<td>0.0518</td>
<td>0.0454</td>
<td>0.0448</td>
<td><b>0.038</b></td>
<td>0.0484</td>
<td>0.0546</td>
<td>0.0487</td>
<td>0.0448</td>
<td><b>0.0402</b></td>
<td>0.0519</td>
<td>0.0579</td>
<td>0.0516</td>
<td>0.0448</td>
</tr>
<tr><td><b>1</b></td>
<td>0.0566</td>
<td><b>0.0327</b></td>
<td>0.0369</td>
<td>0.0331</td>
<td>0.039</td>
<td><b>0.0316</b></td>
<td>0.0357</td>
<td>0.0407</td>
<td>0.036</td>
<td>0.039</td>
<td><b>0.0326</b></td>
<td>0.0397</td>
<td>0.0452</td>
<td>0.04</td>
<td>0.039</td>
<td><b>0.0339</b></td>
<td>0.0423</td>
<td>0.0481</td>
<td>0.0427</td>
<td>0.039</td>
<td><b>0.0357</b></td>
<td>0.0456</td>
<td>0.0516</td>
<td>0.0454</td>
<td>0.039</td>
</tr>
<tr><td><b>2</b></td>
<td>0.0526</td>
<td><b>0.0304</b></td>
<td>0.033</td>
<td>0.0309</td>
<td>0.0345</td>
<td><b>0.0298</b></td>
<td>0.0323</td>
<td>0.0358</td>
<td>0.0326</td>
<td>0.0345</td>
<td><b>0.0304</b></td>
<td>0.0352</td>
<td>0.0395</td>
<td>0.0355</td>
<td>0.0345</td>
<td><b>0.0312</b></td>
<td>0.0372</td>
<td>0.0419</td>
<td>0.0377</td>
<td>0.0345</td>
<td><b>0.0324</b></td>
<td>0.0398</td>
<td>0.045</td>
<td>0.0399</td>
<td>0.0345</td>
</tr>
<tr><td><b>4</b></td>
<td>0.0493</td>
<td><b>0.0288</b></td>
<td>0.0306</td>
<td>0.0293</td>
<td>0.0313</td>
<td><b>0.0284</b></td>
<td>0.03</td>
<td>0.0322</td>
<td>0.0304</td>
<td>0.0313</td>
<td><b>0.0289</b></td>
<td>0.0319</td>
<td>0.0349</td>
<td>0.0323</td>
<td>0.0313</td>
<td><b>0.0295</b></td>
<td>0.0334</td>
<td>0.0367</td>
<td>0.0338</td>
<td>0.0313</td>
<td><b>0.0303</b></td>
<td>0.0353</td>
<td>0.0392</td>
<td>0.0355</td>
<td>0.0313</td>
</tr>
<tr><td><b>8</b></td>
<td>0.0466</td>
<td><b>0.0274</b></td>
<td>0.0289</td>
<td>0.028</td>
<td>0.0293</td>
<td><b>0.027</b></td>
<td>0.0285</td>
<td>0.0299</td>
<td>0.0288</td>
<td>0.0293</td>
<td><b>0.0276</b></td>
<td>0.0298</td>
<td>0.0316</td>
<td>0.0302</td>
<td>0.0293</td>
<td><b>0.0282</b></td>
<td>0.0307</td>
<td>0.0328</td>
<td>0.0311</td>
<td>0.0293</td>
<td><b>0.0289</b></td>
<td>0.032</td>
<td>0.0346</td>
<td>0.0323</td>
<td>0.0293</td>
</tr>
</tbody>
</table>


### 5.4 Test MSE vs. &epsilon; (plots with error bars)

Each figure shows one dataset at one `r_outer`: the mean test MSE of the five methods over &epsilon;, with &plusmn; 1 standard error
bars (20 trials). The y-axis is logarithmic. Points are shifted slightly horizontally so the error bars do not overlap.
The figures below are examples: `r_outer` = 2.5 d for Tecator, Crime and the synthetic datasets, and `r_outer` = 0.25 n (n = total number of samples) for California Housing, Wine White and Superconductivity. Swap in any figure from the index.

**Tecator, r_outer = 250** (r_outer / d = 2.50)

<img src="figures3/tecator_r250.png" width="640">

**Crime, r_outer = 248** (r_outer / d = 2.51)

<img src="figures3/crime_r248.png" width="640">

**Synthetic Gaussian, r_outer = 2560** (r_outer / d = 2.50)

<img src="figures3/synthetic_gaussian_r2560.png" width="640">

**Synthetic MLP, r_outer = 2560** (r_outer / d = 2.50)

<img src="figures3/synthetic_mlp_r2560.png" width="640">

**California Housing, r_outer = 5160** (r_outer / n = 0.25)

<img src="figures3/california_housing_r5160.png" width="640">

**Wine White, r_outer = 1225** (r_outer / n = 0.25)

<img src="figures3/wine_white_r1225.png" width="640">

**Superconductivity, r_outer = 5316** (r_outer / n = 0.25)

<img src="figures3/superconductivity_r5316.png" width="640">


**Index of all figures** (`figures3/<dataset>_r<r_outer>.png`):

| Dataset | Figures (one per r_outer) |
|---|---|
| Tecator | [22](figures3/tecator_r22.png) &middot; [43](figures3/tecator_r43.png) &middot; [86](figures3/tecator_r86.png) &middot; [172](figures3/tecator_r172.png) &middot; [200](figures3/tecator_r200.png) &middot; [250](figures3/tecator_r250.png) |
| Crime | [25](figures3/crime_r25.png) &middot; [50](figures3/crime_r50.png) &middot; [99](figures3/crime_r99.png) &middot; [200](figures3/crime_r200.png) &middot; [248](figures3/crime_r248.png) |
| Synthetic Gaussian | [1024](figures3/synthetic_gaussian_r1024.png) &middot; [2048](figures3/synthetic_gaussian_r2048.png) &middot; [2560](figures3/synthetic_gaussian_r2560.png) &middot; [4096](figures3/synthetic_gaussian_r4096.png) &middot; [8192](figures3/synthetic_gaussian_r8192.png) |
| Synthetic MLP | [1024](figures3/synthetic_mlp_r1024.png) &middot; [2048](figures3/synthetic_mlp_r2048.png) &middot; [2560](figures3/synthetic_mlp_r2560.png) &middot; [4096](figures3/synthetic_mlp_r4096.png) &middot; [8192](figures3/synthetic_mlp_r8192.png) |
| California Housing | [20](figures3/california_housing_r20.png) &middot; [80](figures3/california_housing_r80.png) &middot; [2580](figures3/california_housing_r2580.png) &middot; [5160](figures3/california_housing_r5160.png) &middot; [10320](figures3/california_housing_r10320.png) |
| Wine White | [28](figures3/wine_white_r28.png) &middot; [110](figures3/wine_white_r110.png) &middot; [612](figures3/wine_white_r612.png) &middot; [1225](figures3/wine_white_r1225.png) &middot; [2449](figures3/wine_white_r2449.png) |
| Superconductivity | [203](figures3/superconductivity_r203.png) &middot; [810](figures3/superconductivity_r810.png) &middot; [2658](figures3/superconductivity_r2658.png) &middot; [5316](figures3/superconductivity_r5316.png) &middot; [10632](figures3/superconductivity_r10632.png) |

## 6. Notes and limitations

* **Wine Red is not included.**
* **Same &delta; for all methods:** every method has total &delta; = 10<sup>-6</sup>, so the guarantees are identical at each &epsilon;. Results from earlier report versions (different &delta; settings) are superseded.
* **Intercept:** DP-JLT is fitted with an intercept and GaussMix without one. Except for Crime (pre-standardized features), the features and targets are not centred in these experiments (see section 2), so an intercept could matter, especially for the Synthetic MLP (positive features) and the wine / California / Superconductivity targets (`y / max|y|` has a non-zero mean). The effect was not tested.
* **Implementation vs. paper:** the GaussMix-family code follows the reference repository. Three places were found where the
  repository's code differs from the paper's written algorithms: (1) the first term of the Renyi-to-DP conversion (Eq. 2) omits the factor
  1 + C<sub>max</sub> in the code; (2) the noise on the private smallest-eigenvalue test; and (3) the constants of the Sheffet baselines. The repository's version is used here
  because it is what produced the paper's figures. For item (1), the paper's version needs more noise: on Tecator the calibrated noise variance was 15-45% larger in a separate test.
  In the paper's experiment figures that were checked, `r_outer = 2.5 d` is used throughout; the other sizes here go beyond that setting.
* **Single split:** every trial uses the same train/test split (seed 42), so the error bars reflect randomness of the mechanisms,
  not of the data split.
* **Means and outliers:** means of heavy-tailed errors (the `r_outer` &asymp; d cells) are dominated by a few trials, and
  plus/minus one standard error is not a confidence interval there.
* **No non-private baseline:** the per-trial CSVs do not store the non-private least-squares error. Add it if you want a floor in the plots.
* **Scales differ between datasets** (see section 4), so MSE values should not be compared across datasets.

## 7. Reproducing

```bash
# DP-JLT (writes results/<dataset>_<clip>_all_trials.csv and _aggregated.csv)
bash job.sh
# GaussMix, Sheffet, Sheffet-GM, AdaSSP (writes results/gaussmix_<dataset>_<clip>_*.csv)
bash gaussmix_job.sh
# tables and figures in this document
python report/make_report.py --results results --out report
```

The two job scripts are listed in full in [section 8](#8-job-scripts) (cluster-specific scheduler headers omitted; run them
through your scheduler with one core per parallel seed). Settings (dataset, `r_outer` grid, &epsilon; grid, number of trials, &delta;) are at the top of each job script. For wine datasets set
`task="regression"`. Each job script runs one seed per CPU core in parallel (`n_parallel`, default `SLURM_CPUS_PER_TASK`).

```
report/
  README.md
  make_report.py                       builds the tables and figures from the results CSVs
  figures3/<dataset>_r<r_outer>.png     36 figures
  tables/test_mse_summary_long.csv     mean / std / sem / n per (dataset, method, eps, r_outer)
  tables/<dataset>_test_mse_mean.csv   wide mean tables
  tables/<dataset>_test_mse.html       the HTML tables used above
```

## 8. Job scripts

The current versions of the two job scripts (scheduler header omitted). Only one dataset block is active at a time; uncomment the one you need and
edit the settings at the top (`r_outer` grid, &epsilon; grid, number of trials, &delta;, task). Both scripts run one seed per
core in parallel (`n_parallel`, which defaults to the number of cores allocated to the job, or 4 outside a scheduler), merge the
per-seed results into one CSV and aggregate over seeds.

<details>
<summary><b>job.sh</b> &mdash; DP-JLT</summary>

```bash
cd ${HOME}/DP_JLT/ || exit 1


eps_set=(0.25 0.5 1.0 2.0 4.0 8.0)
# eps_set=(8.0 4.0)

# ell_set=(15 20 25 30 35)
ell_set=(25)

# total delta_DP; delta_conv = delta_samp = delta_dp / (2 + e^eps), computed per epsilon below
delta_dp=1e-6

# Task type passed to the python scripts (--task): auto | regression | binary | multiclass.
# "auto" treats integer labels with <= 20 distinct values as MULTICLASS, so datasets whose target is an
# integer score (wine quality 3-9) must be forced to regression -- see the wine blocks below.
task="auto"

# dataset="mnist38"
# ##m=784
# r_outer_set=(1396 1882 2793 5586 11172)

# dataset="mnist"
# #m=784
# r_outer_set=(1882 7000 14000 28000 56000)

# dataset="tecator"
# #m=100
# r_outer_set=(22 43 86 172 200 250)

# dataset="crime"
# #m=99
# r_outer_set=(25 50 99 200 248)

# dataset="synthetic_gaussian"
# #m=1024
# r_outer_set=(8192 4096 2560 2048 1024)

# dataset="synthetic_mlp"
# #m=1024
# r_outer_set=(8192 4096 2560 2048 1024)

# California Housing
dataset="california_housing"
# n=20640, d=8
r_outer_set=(20 80 2580 5160 10320)


# # Wine White
# dataset="wine_white"
# task="regression"     # quality is an integer score; without this it is auto-detected as multiclass
# # n=4898, d=11
# r_outer_set=(28 110 612 1225 2449)


# # Superconductivity
# dataset="superconductivity"
# # n=21263, d=81
# r_outer_set=(203 810 2658 5316 10632)


# Row norm bound:
# inf = noclip
# 1   = clip
# row_norm_bound="inf"
row_norm_bound=1


# ------------------------------------------------------------
# Repeated trials: the sketch is re-drawn with a different --seed each trial.
# (The train/test split stays fixed: --split_seed is not changed.)
# ------------------------------------------------------------
n_trials=20
base_seed=0
seed_set=($(seq ${base_seed} $((base_seed + n_trials - 1))))


# ============================================================
# Determine clip / noclip status
# ============================================================

if [[ "$row_norm_bound" == "inf" ]]; then
    clip_status="noclip"
else
    clip_status="clip"
fi

echo "====== TRAINING: ${dataset}_${clip_status} (${n_trials} trials, seeds: ${seed_set[*]}) ======"


# ============================================================
# Create output directories
# ============================================================

mkdir -p results output error

all_trials_csv="results/${dataset}_${clip_status}_all_trials.csv"
aggregated_csv="results/${dataset}_${clip_status}_aggregated.csv"


# ============================================================
# Parallel settings
# One worker per seed (trial).  Each worker runs all (eps, r_outer, ell) settings for its seed
# sequentially and writes its own part file, so no two processes ever write the same file;
# the parts are merged into the all-trials CSV afterwards.
# n_parallel defaults to the cores SLURM gave the job (--cpus-per-task).
# ============================================================

n_parallel=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 1 BLAS thread per run, parallelism is across seeds

parts_dir="results/.parts_jlt_${dataset}_${clip_status}_${SLURM_JOB_ID:-$$}"   # own name + job id: never shared with another job or with gaussmix_job.sh
rm -rf "$parts_dir"; mkdir -p "$parts_dir"

# ------------------------------------------------------------
# Worker: all settings of ONE seed, sequentially
# ------------------------------------------------------------

run_seed() {
    local seed=$1
    local part="$parts_dir/seed_${seed}.csv"
    local ok=0 bad=0 rows_before rows_after status

    for eps in "${eps_set[@]}"; do
    for r_outer in "${r_outer_set[@]}"; do
    for ell in "${ell_set[@]}"; do

        delta_each=$(awk -v d="$delta_dp" -v e="$eps" 'BEGIN{printf "%.10e", d/(2+exp(e))}')

        echo ""
        echo "=== seed=$seed  epsilon=$eps  r_outer=$r_outer  ell=$ell  dataset=$dataset ($clip_status) ==="

        rows_before=$(wc -l < "$part" 2>/dev/null || echo 0)

        python -u main.py \
                    --dataset "$dataset" \
                    --task "$task" \
                    --data_dir data \
                    --methods sketch \
                    --model_type linear \
                    --epsilon "$eps" \
                    --ell "$ell" \
                    --delta_conv "$delta_each" \
                    --delta_samp "$delta_each" \
                    --r_outer "$r_outer" \
                    --row_norm_bound "$row_norm_bound" \
                    --seed "$seed" \
                    --sketch_dir "$parts_dir/sketch_seed_${seed}" \
                    --out_csv "$part"
        status=$?
        rows_after=$(wc -l < "$part" 2>/dev/null || echo 0)

        # failed if python returned non-zero OR it did not append any row to the part file
        if [ $status -ne 0 ] || [ "$rows_after" -le "$rows_before" ]; then
            echo "WARNING: Experiment failed!  epsilon=$eps, r_outer=$r_outer, ell=$ell, seed=$seed (exit status $status)"
            bad=$((bad + 1))
        else
            ok=$((ok + 1))
        fi
    done
    done
    done
    echo "$ok $bad" > "$parts_dir/seed_${seed}.status"
}


# ------------------------------------------------------------
# Launch: at most n_parallel seeds at a time (needs bash >= 4.3 for wait -n)
# Per-seed logs: $parts_dir/seed_<seed>.log  (live: tail -f)
# ------------------------------------------------------------

echo "Running ${n_trials} seeds, ${n_parallel} in parallel"

for seed in "${seed_set[@]}"; do
    run_seed "$seed" > "$parts_dir/seed_${seed}.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$n_parallel" ]; do
        wait -n
    done
done
wait


# ------------------------------------------------------------
# Print the per-seed logs in order, merge the part files, count successes
# ------------------------------------------------------------

success=0
first=1
rm -f "$all_trials_csv"
for seed in "${seed_set[@]}"; do
    cat "$parts_dir/seed_${seed}.log"
    if [ -s "$parts_dir/seed_${seed}.status" ]; then
        read ok bad < "$parts_dir/seed_${seed}.status"
        success=$((success + ok))
    else
        echo "WARNING: seed $seed did not finish (no status file)"
    fi
    if [ -s "$parts_dir/seed_${seed}.csv" ]; then
        if [ $first -eq 1 ]; then
            cat "$parts_dir/seed_${seed}.csv" > "$all_trials_csv"; first=0
        else
            tail -n +2 "$parts_dir/seed_${seed}.csv" >> "$all_trials_csv"
        fi
    fi
done
total=$(( n_trials * ${#eps_set[@]} * ${#r_outer_set[@]} * ${#ell_set[@]} ))
failed=$((total - success))
rm -rf "$parts_dir"

# ============================================================
# Collect all trials into one CSV, aggregate over seeds,
#   <dataset>_<clip>_all_trials.csv : one row per (eps, r_outer, ell, seed)
#   <dataset>_<clip>_aggregated.csv : mean / std / sem / n per (eps, r_outer, ell)
# Malformed rows are skipped (reported in the log).
# The all-trials CSV is written directly by main.py (--out_csv), one row appended per run.
# ============================================================

DATASET="$dataset" CLIP_STATUS="$clip_status" \
EPS_SET="${eps_set[*]}" R_OUTER_SET="${r_outer_set[*]}" \
ELL_SET="${ell_set[*]}" SEED_SET="${seed_set[*]}" \
ALL_TRIALS_CSV="$all_trials_csv" AGG_CSV="$aggregated_csv" \
python - <<'PY'

import csv
import math
import os

import numpy as np

dataset = os.environ["DATASET"]
clip_status = os.environ["CLIP_STATUS"]
eps_set = os.environ["EPS_SET"].split()
r_outer_set = os.environ["R_OUTER_SET"].split()
ell_set = os.environ["ELL_SET"].split()
seed_set = os.environ["SEED_SET"].split()
all_trials_csv = os.environ["ALL_TRIALS_CSV"]
agg_csv = os.environ["AGG_CSV"]


def num(x):
    """float(x), or NaN for an empty cell (e.g. no accuracy for regression)."""
    return float(x) if x not in ("", None) else float("nan")


# ------------------------------------------------------------
# 1. All trials (long format, easy to load with pandas)
# ------------------------------------------------------------

rows, skipped = [], 0
try:
    with open(all_trials_csv, newline="") as f:
        for rec in csv.DictReader(f):
            try:
                rows.append(dict(
                    dataset=rec["dataset"], clip_status=rec["clip_status"],
                    epsilon=float(rec["epsilon"]), r_outer=int(rec["r_outer"]),
                    ell=int(rec["ell"]), seed=int(rec["seed"]),
                    sketch_lambda=num(rec["sketch_lambda"]),
                    accuracy=num(rec["accuracy"]), train_mse=num(rec["train_mse"]),
                    test_mse=num(rec["test_mse"])))
            except (KeyError, TypeError, ValueError) as e:
                print(f"WARNING: skipping malformed row {rec}: {e!r}")
                skipped += 1
except FileNotFoundError:
    print(f"WARNING: {all_trials_csv} not found (no run succeeded?)")

cols = ["dataset", "clip_status", "epsilon", "r_outer", "ell", "seed",
        "sketch_lambda", "accuracy", "train_mse", "test_mse"]
with open(all_trials_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v)
                    for k, v in r.items()})

# ------------------------------------------------------------
# 2. Aggregate over seeds
# ------------------------------------------------------------

metrics = ["train_mse", "test_mse", "accuracy"]
groups = {}
for r in rows:
    groups.setdefault((r["epsilon"], r["r_outer"], r["ell"]), []).append(r)

agg = []
for (eps, r_outer, ell), g in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
    rec = dict(epsilon=eps, r_outer=r_outer, ell=ell, n_trials=len(g),
               sketch_lambda=g[0]["sketch_lambda"])
    for m in metrics:
        v = np.array([x[m] for x in g], dtype=float)
        v = v[~np.isnan(v)]
        n = len(v)
        mean = float(v.mean()) if n else float("nan")
        std = float(v.std(ddof=1)) if n > 1 else float("nan")
        rec[m + "_mean"] = mean
        rec[m + "_std"] = std
        rec[m + "_sem"] = std / math.sqrt(n) if n > 1 else float("nan")
    agg.append(rec)

agg_cols = (["epsilon", "r_outer", "ell", "n_trials", "sketch_lambda"]
            + [f"{m}_{s}" for m in metrics for s in ("mean", "std", "sem")])
with open(agg_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=agg_cols)
    w.writeheader()
    for rec in agg:
        w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v)
                    for k, v in rec.items()})

print("\n====== SUMMARY GENERATION COMPLETED ======")
print(f"Trials collected:  {len(rows)}")
print(f"Skipped results:   {skipped}")
print(f"All trials CSV:    {all_trials_csv}")
print(f"Aggregated CSV:    {agg_csv}")

PY


# ============================================================
# Final report
# ============================================================

echo ""
echo "=================================================="
echo "====== ALL EXPERIMENTS FINISHED ======"
echo "=================================================="

echo "Dataset:       $dataset"
echo "Clip status:   $clip_status"
echo "Trials/config: $n_trials (seeds ${seed_set[*]})"
echo "Total runs:    $total"
echo "Successful:    $success"
echo "Failed:        $failed"

echo ""
echo "All trials CSV:        $all_trials_csv"
echo "Aggregated CSV:        $aggregated_csv"

echo ""
echo "====== DONE ======"
```

</details>

<details>
<summary><b>gaussmix_job.sh</b> &mdash; GaussMix, Sheffet, Sheffet-GM, AdaSSP</summary>

```bash
# GaussMix (linear mixing) + Sheffet + AdaSSP on the same data, preprocessing and
# (epsilon, r_outer, seeds) grid as the DP-JLT job script.  r_outer = number of sketch rows k.
# Output files mirror the DP-JLT ones, prefixed with "gaussmix_" and with an extra `method` column.

cd ${HOME}/DP_JLT/ || exit 1


eps_set=(0.25 0.5 1.0 2.0 4.0 8.0)
# eps_set=(8.0 4.0)

# (no ell: it is a parameter of the discrete-Gaussian sampler, GaussMix has none)

# Task type passed to the python scripts (--task): auto | regression | binary | multiclass.
# "auto" treats integer labels with <= 20 distinct values as MULTICLASS, so datasets whose target is an
# integer score (wine quality 3-9) must be forced to regression -- see the wine blocks below.
task="auto"

# dataset="mnist38"
# ##m=784
# r_outer_set=(1396 1882 2793 5586 11172)

# dataset="mnist"      # 10-class one-hot: NOT supported (GaussMix has a scalar response)
# #m=784
# r_outer_set=(1882 7000 14000 28000 56000)

# dataset="tecator"
# #m=100
# r_outer_set=(22 43 86 172 200 250)

dataset="crime"
#m=99
r_outer_set=(25 50 99 200 248)

# dataset="synthetic_gaussian"
# #m=1024
# r_outer_set=(8192 4096 2560 2048 1024)

# dataset="synthetic_mlp"
# #m=1024
# r_outer_set=(8192 4096 2560 2048 1024)

# California Housing
# dataset="california_housing"
# # n=20640, d=8
# r_outer_set=(20 80 2580 5160 10320)


# # Wine White
# dataset="wine_white"
# task="regression"     # quality is an integer score; without this it is auto-detected as multiclass
# # n=4898, d=11
# r_outer_set=(28 110 612 1225 2449)


# # Superconductivity
# dataset="superconductivity"
# # n=21263, d=81
# r_outer_set=(203 810 2658 5316 10632)

# Row norm bound:
# inf = noclip
# 1   = clip
# row_norm_bound="inf"
row_norm_bound=1


# delta of the GaussMix methods (passed as --delta, the same value for every epsilon)
dp_delta=1e-6

# AdaSSP lambda_min line: "paper" (Wang '18) or "reference" (literal GaussMix code, stray '/')
adassp_variant="paper"

# methods to run: linear_mixing sheffet sheffet_ours adassp
methods=(linear_mixing sheffet sheffet_ours adassp)


# ------------------------------------------------------------
# Repeated trials: the mechanisms are re-drawn with a different --seed each trial.
# (The train/test split stays fixed: --split_seed is not changed.)
# ------------------------------------------------------------
n_trials=20
base_seed=0
seed_set=($(seq ${base_seed} $((base_seed + n_trials - 1))))


# ============================================================
# Determine clip / noclip status
# ============================================================

if [[ "$row_norm_bound" == "inf" ]]; then
    clip_status="noclip"
else
    clip_status="clip"
fi

echo "====== GAUSSMIX: ${dataset}_${clip_status} (${n_trials} trials, seeds: ${seed_set[*]}) ======"


# ============================================================
# Create output directories
# ============================================================

mkdir -p results output error

all_trials_csv="results/gaussmix_${dataset}_${clip_status}_all_trials.csv"
aggregated_csv="results/gaussmix_${dataset}_${clip_status}_aggregated.csv"


# ============================================================
# Parallel settings
# One worker per seed (trial).  Each worker runs all (eps, r_outer) settings for its seed
# sequentially and writes its own part file, so no two processes ever write the same file;
# the parts are merged into the all-trials CSV afterwards.
# n_parallel defaults to the cores SLURM gave the job (--cpus-per-task).
# ============================================================

n_parallel=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 1 BLAS thread per run, parallelism is across seeds

parts_dir="results/.parts_gaussmix_${dataset}_${clip_status}_${SLURM_JOB_ID:-$$}"   # own name + job id: never shared with another job or with job.sh
rm -rf "$parts_dir"; mkdir -p "$parts_dir"

# ------------------------------------------------------------
# Worker: all settings of ONE seed, sequentially
# ------------------------------------------------------------

run_seed() {
    local seed=$1
    local part="$parts_dir/seed_${seed}.csv"
    local ok=0 bad=0 rows_before rows_after status

    for eps in "${eps_set[@]}"; do
    for r_outer in "${r_outer_set[@]}"; do

        echo ""
        echo "=== seed=$seed  epsilon=$eps  r_outer=$r_outer  dataset=$dataset ($clip_status) ==="

        rows_before=$(wc -l < "$part" 2>/dev/null || echo 0)

        python -u gaussmix_main.py \
                    --dataset "$dataset" \
                    --task "$task" \
                    --data_dir data \
                    --methods "${methods[@]}" \
                    --epsilon "$eps" \
                    --delta "$dp_delta" \
                    --adassp_variant "$adassp_variant" \
                    --r_outer "$r_outer" \
                    --row_norm_bound "$row_norm_bound" \
                    --seed "$seed" \
                    --out_csv "$part"
        status=$?
        rows_after=$(wc -l < "$part" 2>/dev/null || echo 0)

        # failed if python returned non-zero OR it did not append any row to the part file
        if [ $status -ne 0 ] || [ "$rows_after" -le "$rows_before" ]; then
            echo "WARNING: Experiment failed!  epsilon=$eps, r_outer=$r_outer, seed=$seed (exit status $status)"
            bad=$((bad + 1))
        else
            ok=$((ok + 1))
        fi
    done
    done
    echo "$ok $bad" > "$parts_dir/seed_${seed}.status"
}


# ------------------------------------------------------------
# Launch: at most n_parallel seeds at a time (needs bash >= 4.3 for wait -n)
# Per-seed logs: $parts_dir/seed_<seed>.log  (live: tail -f)
# ------------------------------------------------------------

echo "Running ${n_trials} seeds, ${n_parallel} in parallel"

for seed in "${seed_set[@]}"; do
    run_seed "$seed" > "$parts_dir/seed_${seed}.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$n_parallel" ]; do
        wait -n
    done
done
wait


# ------------------------------------------------------------
# Print the per-seed logs in order, merge the part files, count successes
# ------------------------------------------------------------

success=0
first=1
rm -f "$all_trials_csv"
for seed in "${seed_set[@]}"; do
    cat "$parts_dir/seed_${seed}.log"
    if [ -s "$parts_dir/seed_${seed}.status" ]; then
        read ok bad < "$parts_dir/seed_${seed}.status"
        success=$((success + ok))
    else
        echo "WARNING: seed $seed did not finish (no status file)"
    fi
    if [ -s "$parts_dir/seed_${seed}.csv" ]; then
        if [ $first -eq 1 ]; then
            cat "$parts_dir/seed_${seed}.csv" > "$all_trials_csv"; first=0
        else
            tail -n +2 "$parts_dir/seed_${seed}.csv" >> "$all_trials_csv"
        fi
    fi
done
total=$(( n_trials * ${#eps_set[@]} * ${#r_outer_set[@]} ))
failed=$((total - success))
rm -rf "$parts_dir"

# ============================================================
# Collect all trials into one CSV, aggregate over seeds,
#   gaussmix_<dataset>_<clip>_all_trials.csv : one row per (method, eps, r_outer, seed);
#                                              written directly by gaussmix_main.py (--out_csv)
#   gaussmix_<dataset>_<clip>_aggregated.csv : mean / std / sem / n per (method, eps, r_outer)
# Same columns, in the same order, as the DP-JLT CSVs (ell / sketch_lambda left empty),
# plus `method` and `sigma` appended at the end.
# Malformed rows are skipped (reported in the log).
# ============================================================

DATASET="$dataset" CLIP_STATUS="$clip_status" \
EPS_SET="${eps_set[*]}" R_OUTER_SET="${r_outer_set[*]}" \
METHODS="${methods[*]}" SEED_SET="${seed_set[*]}" \
ALL_TRIALS_CSV="$all_trials_csv" AGG_CSV="$aggregated_csv" \
python - <<'PY'

import csv
import math
import os

import numpy as np

dataset = os.environ["DATASET"]
clip_status = os.environ["CLIP_STATUS"]
eps_set = os.environ["EPS_SET"].split()
r_outer_set = os.environ["R_OUTER_SET"].split()
methods = os.environ["METHODS"].split()
seed_set = os.environ["SEED_SET"].split()
all_trials_csv = os.environ["ALL_TRIALS_CSV"]
agg_csv = os.environ["AGG_CSV"]

def num(x):
    """float(x), or NaN for an empty cell (e.g. no accuracy for regression)."""
    return float(x) if x not in ("", None) else float("nan")


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.10g}"
    return v


# ------------------------------------------------------------
# 1. All trials (long format, easy to load with pandas)
# ------------------------------------------------------------

rows, skipped = [], 0
try:
    with open(all_trials_csv, newline="") as f:
        for rec in csv.DictReader(f):
            try:
                rows.append(dict(
                    dataset=rec["dataset"], clip_status=rec["clip_status"],
                    epsilon=float(rec["epsilon"]), r_outer=int(rec["r_outer"]),
                    ell=float("nan"), seed=int(rec["seed"]), sketch_lambda=float("nan"),
                    accuracy=num(rec["accuracy"]), train_mse=num(rec["train_mse"]),
                    test_mse=num(rec["test_mse"]), method=rec["method"],
                    sigma=num(rec["sigma"])))
            except (KeyError, TypeError, ValueError) as e:
                print(f"WARNING: skipping malformed row {rec}: {e!r}")
                skipped += 1
except FileNotFoundError:
    print(f"WARNING: {all_trials_csv} not found (no run succeeded?)")

cols = ["dataset", "clip_status", "epsilon", "r_outer", "ell", "seed",
        "sketch_lambda", "accuracy", "train_mse", "test_mse", "method", "sigma"]
with open(all_trials_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: fmt(v) for k, v in r.items()})

# ------------------------------------------------------------
# 2. Aggregate over seeds
# ------------------------------------------------------------

metrics = ["train_mse", "test_mse", "accuracy"]
groups = {}
for r in rows:
    groups.setdefault((r["method"], r["epsilon"], r["r_outer"]), []).append(r)

agg = []
for (method, eps, r_outer), g in sorted(
        groups.items(), key=lambda kv: (methods.index(kv[0][0]), kv[0][2], kv[0][1])):
    rec = dict(epsilon=eps, r_outer=r_outer, ell=float("nan"), n_trials=len(g),
               sketch_lambda=float("nan"), method=method,
               sigma=float(np.nanmean([x["sigma"] for x in g])))
    for m in metrics:
        v = np.array([x[m] for x in g], dtype=float)
        v = v[~np.isnan(v)]
        n = len(v)
        mean = float(v.mean()) if n else float("nan")
        std = float(v.std(ddof=1)) if n > 1 else float("nan")
        rec[m + "_mean"] = mean
        rec[m + "_std"] = std
        rec[m + "_sem"] = std / math.sqrt(n) if n > 1 else float("nan")
    agg.append(rec)

agg_cols = (["epsilon", "r_outer", "ell", "n_trials", "sketch_lambda"]
            + [f"{m}_{s}" for m in metrics for s in ("mean", "std", "sem")]
            + ["method", "sigma"])
with open(agg_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=agg_cols)
    w.writeheader()
    for rec in agg:
        w.writerow({k: fmt(v) for k, v in rec.items()})

print("\n====== SUMMARY GENERATION COMPLETED ======")
print(f"Rows collected:    {len(rows)}")
print(f"Skipped results:   {skipped}")
print(f"All trials CSV:    {all_trials_csv}")
print(f"Aggregated CSV:    {agg_csv}")

PY


# ============================================================
# Final report
# ============================================================

echo ""
echo "=================================================="
echo "====== ALL GAUSSMIX EXPERIMENTS FINISHED ======"
echo "=================================================="

echo "Dataset:       $dataset"
echo "Clip status:   $clip_status"
echo "Trials/config: $n_trials (seeds ${seed_set[*]})"
echo "Total runs:    $total"
echo "Successful:    $success"
echo "Failed:        $failed"

echo ""
echo "All trials CSV:        $all_trials_csv"
echo "Aggregated CSV:        $aggregated_csv"

echo ""
echo "====== DONE ======"
```

</details>
