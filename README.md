# dp_jlt
# DP-JLT Experiments

## 1. Introduction

This repository implements experiments for evaluating the performance of the discrete-Gaussian JLT (DP-JLT) mechanism on different datasets.

The experiments investigate how the privacy budget \(\epsilon\), sketch dimension \(r_{\mathrm{outer}}\) affect model performance, particularly the mean squared error (MSE).

The experiments run on linear (`model_type=linear`) and ridge regression (`model_type=ridge`) and the sketch method (`methods=sketch`).

## 2. Bash Script Guide

The Bash script automates experiments over multiple privacy budgets, sketch dimensions, and values of \(\ell\). It also collects the individual experiment results into a summary CSV file.

### 2.1 Experiment configuration

The following parameters can be modified at the beginning of the Bash script.

**Privacy budgets**

```bash
eps_set=(0.25 0.5 1.0 2.0 4.0 8.0)
```

Specifies the privacy budgets \(\epsilon\) to evaluate.

**Values of \(\ell\)**

```bash
ell_set=(25)
```

Specifies the values of \(\ell\) used in the experiments. Multiple values can be provided, for example:

```bash
ell_set=(15 20 25 30 35)
```

**Dataset and sketch dimensions**

Select a dataset and specify the corresponding values of \(r_{\mathrm{outer}}\). The script includes configurations for the following datasets:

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

1. Privacy budget \(\epsilon\)
2. Sketch dimension \(r_{\mathrm{outer}}\)
3. Parameter \(\ell\)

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
| `epsilon` | Privacy budget \(\epsilon\) |
| `r_outer` | Sketch dimension \(r_{\mathrm{outer}}\) |
| `ell` | Sketch parameter \(\ell\) |
| `accuracy` | Model accuracy |
| `train_mse` | Training mean squared error |
| `test_mse` | Testing mean squared error |

Accuracy, training MSE, and testing MSE are saved with eight decimal places.

The summary CSV is useful for comparing model performance across different privacy budgets, sketch dimensions, and values of \(\ell\).

### 3.3 Experiment progress and final report

During execution, the script prints the current experiment configuration, including:

- Dataset
- Clipping status
- Privacy budget \(\epsilon\)
- Sketch dimension \(r_{\mathrm{outer}}\)
- Parameter \(\ell\)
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
