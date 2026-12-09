# DP-JLT Experiments

## 1. Introduction

This repository implements experiments for evaluating the performance of the discrete-Gaussian JLT (DP-JLT) mechanism on different datasets.

The experiments investigate how the privacy budget `epsilon`, sketch dimension `r_outer`, and parameter `ell` affect model performance, particularly the mean squared error (MSE).

The experiments support different datasets and two row-norm settings:

- **Clipping:** `row_norm_bound=1`, where the input rows are clipped to have a bounded norm.
- **No clipping:** `row_norm_bound="inf"`, where no finite row-norm bound is imposed.

The experiments use ridge regression (`model_type=ridge`) and the sketch method (`methods=sketch`).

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

This section reports the experimental results for linear regression and synthetic datasets. The results compare training MSE, testing MSE, and the corresponding sketch parameter `lambda` across different privacy budgets and sketch dimensions.

All tables use the following convention:

- Rows correspond to sketch dimensions `r_outer`.
- Columns correspond to privacy budgets `epsilon`.
- MSE values are reported to four decimal places.
- Sketch `lambda` values are reported to four decimal places.

### 5.1 Linear Models

#### 5.1.1 Tecator

**Training MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.4822 | 0.4452 | 0.5572 | 0.0714 | 0.0611 | 0.0626 |
| 43 | 0.3590 | 0.0827 | 0.0991 | 0.1161 | 0.0895 | 0.0588 |
| 86 | 0.2704 | 0.2214 | 0.1269 | 0.1330 | 0.0603 | 0.0581 |
| 172 | 0.1043 | 0.1594 | 0.1014 | 0.0883 | 0.0607 | 0.0604 |
| 200 | 0.1153 | 0.0892 | 0.0977 | 0.0816 | 0.0596 | 0.0601 |
| 250 | 0.0793 | 0.1783 | 0.0868 | 0.0593 | 0.0600 | 0.0593 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0.3949 | 0.3593 | 0.4672 | 0.0506 | 0.0485 | 0.0592 |
| 43 | 0.4127 | 0.0570 | 0.0680 | 0.0817 | 0.0617 | 0.0464 |
| 86 | 0.2067 | 0.1645 | 0.0898 | 0.0949 | 0.0470 | 0.0459 |
| 172 | 0.0705 | 0.1133 | 0.0691 | 0.0603 | 0.0480 | 0.0471 |
| 200 | 0.0783 | 0.0607 | 0.0664 | 0.0560 | 0.0489 | 0.0509 |
| 250 | 0.0549 | 0.1284 | 0.0592 | 0.0498 | 0.0474 | 0.0500 |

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
| 25 | 0.8156 | 0.1141 | 0.2596 | 0.4514 | 0.7893 | 0.4294 |
| 50 | 0.4211 | 0.2558 | 0.1973 | 0.2446 | 0.5339 | 0.1605 |
| 99 | 6.1223 | 42.4626 | 1.5406 | 2.1894 | 9.6126 | 1.2129 |
| 200 | 0.1792 | 0.1078 | 0.1132 | 0.0843 | 0.1007 | 0.0893 |
| 248 | 0.1337 | 0.1286 | 0.0948 | 0.0636 | 0.1043 | 0.0712 |

**Testing MSE**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.9917 | 0.1433 | 0.2708 | 0.4220 | 0.8607 | 0.4638 |
| 50 | 0.5336 | 0.3644 | 0.2021 | 0.2127 | 0.5509 | 0.1889 |
| 99 | 7.2885 | 45.6752 | 1.9034 | 2.4976 | 11.4503 | 1.4580 |
| 200 | 0.1742 | 0.1397 | 0.0998 | 0.0831 | 0.0989 | 0.0935 |
| 248 | 0.1349 | 0.1444 | 0.1209 | 0.0838 | 0.1199 | 0.0863 |

**Sketch lambda**

| `r_outer` | 0.25 | 0.50 | 1.00 | 2.00 | 4.00 | 8.00 |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 85.1504 | 44.6655 | 23.4123 | 12.2808 | 6.4593 | 3.4156 |
| 50 | 108.9381 | 57.0360 | 29.8604 | 15.6623 | 8.2534 | 4.3834 |
| 99 | 142.3871 | 74.4419 | 38.9404 | 20.4286 | 10.7852 | 5.7533 |
| 200 | 191.4138 | 99.9639 | 52.2602 | 27.4245 | 14.5043 | 7.7706 |
| 248 | 210.2416 | 109.7668 | 57.3773 | 30.1130 | 15.9341 | 8.5473 |

### 5.2 Synthetic Datasets

#### 5.2.1 Synthetic Gaussian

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

#### 5.2.2 Synthetic MLP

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

## 6. Notes on Results

- Increasing the privacy budget `epsilon` generally reduces the noise required by the mechanism, although the resulting MSE can also depend on the sketch dimension and dataset.
- Larger sketch dimensions often improve performance, particularly for the synthetic datasets.
- The Tecator and Crime results show that the relationship between `r_outer`, `epsilon`, and MSE can be dataset-dependent.
- For Synthetic Gaussian and Synthetic MLP, the smallest tested sketch dimension (`r_outer=1024`) produces substantially larger MSE than the larger sketch dimensions.
- The sketch parameter `lambda` decreases as `epsilon` increases and increases with `r_outer` in the reported experiments.

These results provide a basis for studying the trade-offs between privacy budget, sketch dimension, and model utility.
