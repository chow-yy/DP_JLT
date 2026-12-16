# DP-JLT Experiments

## 1. Introduction

This repository implements experiments for evaluating the performance of the discrete-Gaussian JLT (DP-JLT) mechanism on different datasets.

The experiments investigate how the privacy budget `epsilon`, sketch dimension `r_outer`, and parameter `ell` affect model performance, particularly the mean squared error (MSE).

The experiments support different datasets and two row-norm settings:

- **Clipping:** `row_norm_bound=1`, where the input rows are clipped to have a bounded norm.
- **No clipping:** `row_norm_bound="inf"`, where no finite row-norm bound is imposed.

The experiments use the sketch method (`methods=sketch`). Results are reported for two regression models fitted on the sketched data: ordinary linear regression (`sklearn.LinearRegression`) and ridge regression (`sklearn.Ridge`).

## 2. Bash Script Guide

The Bash script automates experiments over multiple privacy budgets, sketch dimensions, and values of `ell`. It also collects the individual experiment results into a summary CSV file.

### 2.1 Experiment configuration

The following parameters can be modified at the beginning of the Bash script.

**Privacy budgets**

```bash
eps_set=(0.25 0.5 1.0 2.0 4.0 8.0)
```

Specifies the privacy budgets `epsilon` to evaluate.

**Values of ell**

```bash
ell_set=(25)
```

Specifies the values of `ell` used in the experiments. Multiple values can be provided, for example:

```bash
ell_set=(15 20 25 30 35)
```

**Dataset and sketch dimensions**

Select a dataset and specify the corresponding values of `r_outer`. The script includes configurations for the following datasets:

```bash
# MNIST38
# dataset="mnist38"
# r_outer_set=(1396 1882 2793 5586 11172)

# MNIST
# dataset="mnist"
# r_outer_set=(1882 7000 14000 28000 56000)

# Tecator
# dataset="tecator"
# r_outer_set=(22 43 86 172 200 250)

# Crime
# dataset="crime"
# r_outer_set=(25 50 99 200 248)

# Synthetic Gaussian
# dataset="synthetic_gaussian"
# r_outer_set=(8192 4096 2560 2048 1024)

# Synthetic MLP
dataset="synthetic_mlp"
r_outer_set=(8192 4096 2560 2048 1024)
```

Uncomment the desired dataset configuration and comment out the others. Make sure the selected dataset and its corresponding `r_outer_set` are consistent.

**Row-norm bound**

```bash
# inf = no clipping
# 1   = clipping
row_norm_bound=1
```

This parameter determines whether clipping is applied:

- `row_norm_bound=1`: clipping is enabled.
- `row_norm_bound="inf"`: clipping is disabled.

The script automatically determines the clipping status (`clip` or `noclip`) based on this parameter. This status is also used in the output filenames and directories.

### 2.2 Running experiments

After configuring the parameters, run the Bash script from the project directory:

```bash
bash run_experiments.sh
```

The script first creates the output directories:

```text
results/
output/
error/
```

It then executes experiments using the following nested loop order:

1. Privacy budget `epsilon`
2. Sketch dimension `r_outer`
3. Parameter `ell`

For each combination, the script calls `main.py` with the configured parameters:

```bash
python -u main.py \
    --dataset "$dataset" \
    --data_dir data \
    --methods sketch \
    --model_type ridge \
    --epsilon "$eps" \
    --ell "$ell" \
    --delta_conv 1e-6 \
    --delta_samp 1e-6 \
    --r_outer "$r_outer" \
    --row_norm_bound "$row_norm_bound" \
    --sketch_dir "sketched_data_${clip_status}_${r_outer}" \
    --out "$tmp_out"
```

Each experiment saves its results as an individual JSON file under `results/`.

If an experiment fails, the script records the failure and continues with the remaining parameter combinations.

### 2.3 Summary generation

After all experiments finish, the script automatically reads the individual JSON files and generates a summary CSV file.

Experiments with missing or invalid JSON files are skipped, allowing the summary to be generated even if some runs fail.

## 3. Results

The script generates two types of result files.

### 3.1 Individual JSON files

Each experiment produces an individual JSON file under `results/`.

The filename follows this format:

```text
{dataset}_{clip_status}_{r_outer}_eps_{epsilon}_ell_{ell}.json
```

For example:

```text
results/synthetic_mlp_clip_8192_eps_0.25_ell_25.json
```

The JSON file stores the detailed results of the corresponding experiment, including model performance metrics.

### 3.2 Summary CSV file

After all experiments finish, the script generates one summary CSV file:

```text
results/{dataset}_{clip_status}_summary.csv
```

For example:

```text
results/synthetic_mlp_clip_summary.csv
```

The CSV file contains the following columns:

| Column | Description |
|---|---|
| `epsilon` | Privacy budget |
| `r_outer` | Sketch dimension |
| `ell` | Sketch parameter |
| `accuracy` | Model accuracy |
| `train_mse` | Training mean squared error |
| `test_mse` | Testing mean squared error |

Accuracy, training MSE, and testing MSE are saved with eight decimal places.

The summary CSV is useful for comparing model performance across different privacy budgets, sketch dimensions, and values of `ell`.

### 3.3 Experiment progress and final report

During execution, the script prints the current experiment configuration, including:

- Dataset
- Clipping status
- Privacy budget `epsilon`
- Sketch dimension `r_outer`
- Parameter `ell`
- Row-norm bound

At the end, it reports the total number of experiments, successful runs, and failed runs, together with the locations of the individual JSON files and summary CSV.

## 4. Directory Structure

A typical project structure is:

```text
DP_JLT/
├── data/
├── results/
│   ├── {individual experiment JSON files}
│   └── {dataset}_{clip_status}_summary.csv
├── output/
├── error/
├── sketched_data_*/
├── main.py
├── utils_linear_mixing.py
├── run_experiments.sh
└── .gitignore
```

The `results/` directory contains the experiment outputs, while `data/` stores the input datasets. The `output/`, `error/`, and `sketched_data_*/` directories are used for intermediate experiment outputs and logs/data generated during execution.

## 5. Experimental Results

This section reports the results of the sketch method with **clipping** (`row_norm_bound=1`) and `ell=25` for linear and ridge regression on the Tecator and Crime datasets. The tables compare training MSE, testing MSE, and the sketch parameter `lambda` across privacy budgets and sketch dimensions. Results for the synthetic datasets are in Section 5.4.

All Tecator and Crime tables use the following convention:

- Rows correspond to sketch dimensions `r_outer`.
- Columns correspond to privacy budgets `epsilon`.
- Each MSE cell is `mean ± std` over **10 independent trials** (seeds 0-9). The std is the sample standard deviation (`ddof=1`). Values are reported to four decimal places.
- Sketch `lambda` depends only on `epsilon` and `r_outer` (not on the seed or the regression model), so it is reported once per cell with no std. The `lambda` tables are identical for linear and ridge regression and are repeated in each section for convenience.

### 5.1 Linear Regression

#### 5.1.1 Tecator

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.7982 ± 0.9032 | 0.5851 ± 0.6551 | 0.4248 ± 0.4813 | 0.3062 ± 0.3522 | 0.2243 ± 0.2559 | 0.1703 ± 0.1825 |
| 43 | 0.4024 ± 0.6178 | 0.1600 ± 0.1837 | 0.1644 ± 0.0823 | 0.1177 ± 0.0447 | 0.0916 ± 0.0263 | 0.0789 ± 0.0187 |
| 86 | 0.2085 ± 0.1821 | 0.1459 ± 0.0954 | 0.1103 ± 0.0552 | 0.0908 ± 0.0365 | 0.1018 ± 0.0562 | 0.0903 ± 0.0441 |
| 172 | 0.1271 ± 0.0647 | 0.1023 ± 0.0403 | 0.0820 ± 0.0223 | 0.0696 ± 0.0112 | 0.0636 ± 0.0055 | 0.0611 ± 0.0029 |
| 200 | 0.1376 ± 0.0658 | 0.1097 ± 0.0424 | 0.0864 ± 0.0246 | 0.0717 ± 0.0130 | 0.0645 ± 0.0066 | 0.0615 ± 0.0036 |
| 250 | 0.1544 ± 0.0494 | 0.1212 ± 0.0326 | 0.0930 ± 0.0192 | 0.0747 ± 0.0101 | 0.0655 ± 0.0049 | 0.0616 ± 0.0023 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.7047 ± 0.8404 | 0.5069 ± 0.6019 | 0.3611 ± 0.4357 | 0.2554 ± 0.3131 | 0.1841 ± 0.2228 | 0.1380 ± 0.1547 |
| 43 | 0.3568 ± 0.5622 | 0.1355 ± 0.1584 | 0.1268 ± 0.0661 | 0.0895 ± 0.0359 | 0.0704 ± 0.0245 | 0.0623 ± 0.0211 |
| 86 | 0.1935 ± 0.2146 | 0.1304 ± 0.1195 | 0.0968 ± 0.0744 | 0.0797 ± 0.0522 | 0.0790 ± 0.0438 | 0.0702 ± 0.0343 |
| 172 | 0.0922 ± 0.0474 | 0.0730 ± 0.0272 | 0.0590 ± 0.0128 | 0.0519 ± 0.0047 | 0.0496 ± 0.0021 | 0.0493 ± 0.0024 |
| 200 | 0.0981 ± 0.0514 | 0.0770 ± 0.0311 | 0.0609 ± 0.0160 | 0.0523 ± 0.0070 | 0.0495 ± 0.0035 | 0.0491 ± 0.0031 |
| 250 | 0.1099 ± 0.0386 | 0.0843 ± 0.0240 | 0.0641 ± 0.0127 | 0.0528 ± 0.0053 | 0.0485 ± 0.0015 | 0.0477 ± 0.0011 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 81.6326 | 42.8373 | 22.4599 | 11.7818 | 6.1961 | 3.2714 |
| 43 | 103.0075 | 53.9510 | 28.2517 | 14.8185 | 7.8052 | 4.1401 |
| 86 | 134.5062 | 70.3401 | 36.8002 | 19.3048 | 10.1874 | 5.4296 |
| 172 | 179.3806 | 93.6991 | 48.9904 | 25.7067 | 13.5911 | 7.2761 |
| 200 | 191.4138 | 99.9639 | 52.2602 | 27.4245 | 14.5043 | 7.7706 |
| 250 | 210.9849 | 110.1537 | 57.5794 | 30.2192 | 15.9906 | 8.5780 |


#### 5.1.2 Crime

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9173 ± 1.2382 | 0.2601 ± 0.1235 | 0.3089 ± 0.1991 | 0.4222 ± 0.2521 | 0.4481 ± 0.3073 | 0.3761 ± 0.2208 |
| 50 | 0.4443 ± 0.1115 | 0.3415 ± 0.0733 | 0.2561 ± 0.0592 | 0.2080 ± 0.1023 | 0.2045 ± 0.1036 | 0.2203 ± 0.0515 |
| 99 | 13.9096 ± 14.4744 | 10.3852 ± 10.8693 | 8.0760 ± 8.4740 | 6.6641 ± 6.9861 | 5.8650 ± 6.1179 | 10.0455 ± 14.1794 |
| 200 | 0.2120 ± 0.0519 | 0.1636 ± 0.0345 | 0.1320 ± 0.0244 | 0.1124 ± 0.0183 | 0.1007 ± 0.0147 | 0.0940 ± 0.0126 |
| 248 | 0.1519 ± 0.0261 | 0.1215 ± 0.0175 | 0.1011 ± 0.0122 | 0.0880 ± 0.0091 | 0.0801 ± 0.0073 | 0.0754 ± 0.0062 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9592 ± 1.3347 | 0.2596 ± 0.1293 | 0.3124 ± 0.2097 | 0.4296 ± 0.2603 | 0.4502 ± 0.3087 | 0.3700 ± 0.2148 |
| 50 | 0.4588 ± 0.1497 | 0.3572 ± 0.0963 | 0.2515 ± 0.0597 | 0.2195 ± 0.0950 | 0.2204 ± 0.1077 | 0.2341 ± 0.0575 |
| 99 | 15.5906 ± 16.4967 | 11.9561 ± 12.6983 | 9.5397 ± 10.0768 | 8.0569 ± 8.4206 | 7.2355 ± 7.4753 | 11.4875 ± 16.4643 |
| 200 | 0.2382 ± 0.0620 | 0.1873 ± 0.0441 | 0.1547 ± 0.0338 | 0.1359 ± 0.0284 | 0.1263 ± 0.0262 | 0.1222 ± 0.0259 |
| 248 | 0.1718 ± 0.0366 | 0.1390 ± 0.0266 | 0.1177 ± 0.0208 | 0.1054 ± 0.0179 | 0.0993 ± 0.0169 | 0.0972 ± 0.0170 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 85.1504 | 44.6655 | 23.4123 | 12.2808 | 6.4593 | 3.4156 |
| 50 | 108.9381 | 57.0360 | 29.8604 | 15.6623 | 8.2534 | 4.3834 |
| 99 | 142.3871 | 74.4419 | 38.9404 | 20.4286 | 10.7852 | 5.7533 |
| 200 | 191.4138 | 99.9639 | 52.2602 | 27.4245 | 14.5043 | 7.7706 |
| 248 | 210.2416 | 109.7668 | 57.3773 | 30.1130 | 15.9341 | 8.5473 |


### 5.2 Ridge Regression

#### 5.2.1 Tecator

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.7973 ± 0.9013 | 0.5843 ± 0.6530 | 0.4241 ± 0.4792 | 0.3056 ± 0.3501 | 0.2233 ± 0.2530 | 0.1682 ± 0.1774 |
| 43 | 0.3998 ± 0.6146 | 0.1594 ± 0.1825 | 0.1661 ± 0.0841 | 0.1196 ± 0.0466 | 0.0933 ± 0.0276 | 0.0804 ± 0.0190 |
| 86 | 0.1609 ± 0.0841 | 0.1129 ± 0.0426 | 0.0873 ± 0.0253 | 0.0734 ± 0.0146 | 0.0767 ± 0.0268 | 0.0681 ± 0.0175 |
| 172 | 0.1268 ± 0.0631 | 0.1022 ± 0.0387 | 0.0822 ± 0.0211 | 0.0698 ± 0.0106 | 0.0637 ± 0.0054 | 0.0612 ± 0.0030 |
| 200 | 0.1380 ± 0.0656 | 0.1104 ± 0.0422 | 0.0873 ± 0.0246 | 0.0725 ± 0.0132 | 0.0650 ± 0.0070 | 0.0617 ± 0.0039 |
| 250 | 0.1546 ± 0.0490 | 0.1217 ± 0.0321 | 0.0937 ± 0.0188 | 0.0755 ± 0.0098 | 0.0660 ± 0.0047 | 0.0619 ± 0.0022 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.7039 ± 0.8386 | 0.5060 ± 0.6000 | 0.3603 ± 0.4338 | 0.2545 ± 0.3113 | 0.1826 ± 0.2202 | 0.1353 ± 0.1503 |
| 43 | 0.3541 ± 0.5592 | 0.1344 ± 0.1572 | 0.1279 ± 0.0673 | 0.0904 ± 0.0362 | 0.0708 ± 0.0227 | 0.0621 ± 0.0172 |
| 86 | 0.1407 ± 0.1027 | 0.0926 ± 0.0518 | 0.0694 ± 0.0320 | 0.0584 ± 0.0202 | 0.0569 ± 0.0179 | 0.0518 ± 0.0107 |
| 172 | 0.0916 ± 0.0464 | 0.0725 ± 0.0264 | 0.0585 ± 0.0125 | 0.0512 ± 0.0050 | 0.0486 ± 0.0019 | 0.0482 ± 0.0012 |
| 200 | 0.0984 ± 0.0513 | 0.0774 ± 0.0311 | 0.0613 ± 0.0163 | 0.0524 ± 0.0075 | 0.0491 ± 0.0034 | 0.0484 ± 0.0021 |
| 250 | 0.1100 ± 0.0383 | 0.0846 ± 0.0237 | 0.0645 ± 0.0125 | 0.0531 ± 0.0052 | 0.0485 ± 0.0015 | 0.0476 ± 0.0007 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 81.6326 | 42.8373 | 22.4599 | 11.7818 | 6.1961 | 3.2714 |
| 43 | 103.0075 | 53.9510 | 28.2517 | 14.8185 | 7.8052 | 4.1401 |
| 86 | 134.5062 | 70.3401 | 36.8002 | 19.3048 | 10.1874 | 5.4296 |
| 172 | 179.3806 | 93.6991 | 48.9904 | 25.7067 | 13.5911 | 7.2761 |
| 200 | 191.4138 | 99.9639 | 52.2602 | 27.4245 | 14.5043 | 7.7706 |
| 250 | 210.9849 | 110.1537 | 57.5794 | 30.2192 | 15.9906 | 8.5780 |


#### 5.2.2 Crime

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9165 ± 1.2376 | 0.2597 ± 0.1235 | 0.3083 ± 0.1992 | 0.4213 ± 0.2518 | 0.4466 ± 0.3058 | 0.3753 ± 0.2203 |
| 50 | 0.4403 ± 0.1121 | 0.3372 ± 0.0747 | 0.2515 ± 0.0580 | 0.2030 ± 0.1011 | 0.1964 ± 0.0964 | 0.2098 ± 0.0469 |
| 99 | 1.0247 ± 0.3496 | 0.6346 ± 0.2004 | 0.4240 ± 0.1236 | 0.3090 ± 0.0812 | 0.2452 ± 0.0564 | 0.2056 ± 0.0390 |
| 200 | 0.2085 ± 0.0507 | 0.1595 ± 0.0331 | 0.1273 ± 0.0228 | 0.1069 ± 0.0165 | 0.0942 ± 0.0127 | 0.0863 ± 0.0103 |
| 248 | 0.1507 ± 0.0260 | 0.1201 ± 0.0173 | 0.0994 ± 0.0121 | 0.0860 ± 0.0090 | 0.0776 ± 0.0072 | 0.0723 ± 0.0060 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9583 ± 1.3338 | 0.2592 ± 0.1292 | 0.3119 ± 0.2098 | 0.4286 ± 0.2598 | 0.4487 ± 0.3074 | 0.3693 ± 0.2143 |
| 50 | 0.4545 ± 0.1492 | 0.3524 ± 0.0964 | 0.2471 ± 0.0589 | 0.2135 ± 0.0940 | 0.2116 ± 0.1005 | 0.2224 ± 0.0528 |
| 99 | 1.0921 ± 0.3403 | 0.6894 ± 0.1902 | 0.4701 ± 0.1165 | 0.3494 ± 0.0771 | 0.2820 ± 0.0544 | 0.2370 ± 0.0552 |
| 200 | 0.2338 ± 0.0601 | 0.1820 ± 0.0419 | 0.1484 ± 0.0310 | 0.1280 ± 0.0249 | 0.1163 ± 0.0216 | 0.1097 ± 0.0198 |
| 248 | 0.1702 ± 0.0362 | 0.1371 ± 0.0260 | 0.1154 ± 0.0201 | 0.1024 ± 0.0169 | 0.0953 ± 0.0155 | 0.0918 ± 0.0150 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 85.1504 | 44.6655 | 23.4123 | 12.2808 | 6.4593 | 3.4156 |
| 50 | 108.9381 | 57.0360 | 29.8604 | 15.6623 | 8.2534 | 4.3834 |
| 99 | 142.3871 | 74.4419 | 38.9404 | 20.4286 | 10.7852 | 5.7533 |
| 200 | 191.4138 | 99.9639 | 52.2602 | 27.4245 | 14.5043 | 7.7706 |
| 248 | 210.2416 | 109.7668 | 57.3773 | 30.1130 | 15.9341 | 8.5473 |


### 5.3 MSE vs. Privacy Budget at the Largest Sketch Dimension

The figures below plot training MSE (left) and testing MSE (right) against `epsilon` for the largest sketch dimension of each dataset, comparing linear and ridge regression. Markers show the mean over 10 trials and error bars show ± one standard deviation. The two models are offset slightly along the x-axis so the error bars do not overlap.

**Tecator, `r_outer=250`**

![Tecator r_outer=250: train and test MSE vs epsilon](figures/tecator_r250_mse_errorbar.png)

**Crime, `r_outer=248`**

![Crime r_outer=248: train and test MSE vs epsilon](figures/crime_r248_mse_errorbar.png)

### 5.4 Synthetic Datasets

#### 5.4.1 Synthetic Gaussian

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 17.3558 | 0.0369 | 0.6200 | 0.1807 | 0.0334 | 0.1937 |
| 2048 | 0.0036 | 0.0034 | 0.0035 | 0.0034 | 0.0034 | 0.0034 |
| 2560 | 0.0036 | 0.0036 | 0.0034 | 0.0034 | 0.0035 | 0.0034 |
| 4096 | 0.0040 | 0.0034 | 0.0034 | 0.0034 | 0.0034 | 0.0034 |
| 8192 | 0.0035 | 0.0034 | 0.0034 | 0.0033 | 0.0034 | 0.0034 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 17.1377 | 0.0376 | 0.5953 | 0.1831 | 0.0354 | 0.1956 |
| 2048 | 0.0036 | 0.0035 | 0.0036 | 0.0034 | 0.0034 | 0.0034 |
| 2560 | 0.0036 | 0.0035 | 0.0034 | 0.0034 | 0.0035 | 0.0034 |
| 4096 | 0.0040 | 0.0036 | 0.0035 | 0.0034 | 0.0034 | 0.0035 |
| 8192 | 0.0035 | 0.0034 | 0.0035 | 0.0034 | 0.0034 | 0.0033 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 401.2768 | 209.2475 | 109.3167 | 57.4078 | 30.4589 | 16.4382 |
| 2048 | 557.2978 | 290.5020 | 151.7442 | 79.7074 | 42.3278 | 22.8898 |
| 2560 | 620.1909 | 323.2571 | 168.8479 | 88.6970 | 47.1133 | 25.4913 |
| 4096 | 778.0298 | 405.4609 | 211.7730 | 111.2590 | 59.1232 | 32.0180 |
| 8192 | 1090.2527 | 568.0711 | 296.6857 | 155.8915 | 82.8840 | 44.9365 |

#### 5.4.2 Synthetic MLP

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 3.7623 | 1.4270 | 13.1018 | 2.9106 | 3.3692 | 2.1795 |
| 2048 | 0.0147 | 0.0115 | 0.0105 | 0.0097 | 0.0093 | 0.0088 |
| 2560 | 0.0110 | 0.0105 | 0.0098 | 0.0088 | 0.0086 | 0.0083 |
| 4096 | 0.0108 | 0.0095 | 0.0084 | 0.0084 | 0.0081 | 0.0078 |
| 8192 | 0.0096 | 0.0091 | 0.0081 | 0.0079 | 0.0076 | 0.0075 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 3.8348 | 1.4353 | 13.8582 | 2.9348 | 3.3014 | 1.9270 |
| 2048 | 0.0165 | 0.0124 | 0.0113 | 0.0102 | 0.0100 | 0.0095 |
| 2560 | 0.0118 | 0.0112 | 0.0105 | 0.0089 | 0.0094 | 0.0089 |
| 4096 | 0.0113 | 0.0101 | 0.0094 | 0.0092 | 0.0089 | 0.0085 |
| 8192 | 0.0102 | 0.0098 | 0.0087 | 0.0086 | 0.0083 | 0.0081 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 401.2768 | 209.2475 | 109.3167 | 57.4078 | 30.4589 | 16.4382 |
| 2048 | 557.2978 | 290.5020 | 151.7442 | 79.7074 | 42.3278 | 22.8898 |
| 2560 | 620.1909 | 323.2571 | 168.8479 | 88.6970 | 47.1133 | 25.4913 |
| 4096 | 778.0298 | 405.4609 | 211.7730 | 111.2590 | 59.1232 | 32.0180 |
| 8192 | 1090.2527 | 568.0711 | 296.6857 | 155.8915 | 82.8840 | 44.9365 |


