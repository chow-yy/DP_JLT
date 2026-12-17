"""main.py -- baseline / DP-GD / discrete-Gaussian-sketch experiments.

Examples
--------
python main.py --model_type ridge    --methods baseline dp_gd sketch
python main.py --model_type logistic --methods sketch --r_outer 1960 4000
python main.py --model_type linear   --methods baseline --row_norm_bound inf
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from model import Model, MODEL_TYPES
from sketching import discrete_gaussian_jlt_fast, find_min_lambda
from utils import (TASKS, load_dataset, data_preprocess, binarize_labels,
                   evaluate, save_json)


def parse_args():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--dataset", required=True,
                   help="dataset name; loads <data_dir>/<name>_x.csv and _y.csv")
    p.add_argument("--task", default="auto", choices=list(TASKS),
                   help="auto: 2 labels->binary, integer labels (<=20)->multiclass, "
                        "else regression")
    p.add_argument("--classes", type=float, nargs="+", default=None,
                   help="keep only these label values (e.g. --classes 3 8)")
    p.add_argument("--data_dir", default="Data", help="folder with the CSV files")
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--row_norm_bound", type=float, default=1.0,
                   help="row clipping for the private methods (dp_gd, sketch); "
                        "use inf to disable. The baseline is never clipped.")
    # model
    p.add_argument("--model_type", choices=MODEL_TYPES, default="ridge")          #"Options: linear, ridge, logistic.   Non-private linear/ridge use scikit-learn; DP linear/ridge and logistic use GD from scratch. "
    p.add_argument("--lam", type=float, default=1.0, help="model ridge penalty")
    p.add_argument("--methods", nargs="+", default=["baseline", "dp_gd", "sketch"],
                   choices=["baseline", "dp_gd", "sketch"])         
    # DP-GD
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=None, help="if None, set to min(1e-6, 1/n_train^2)")
    p.add_argument("--clip_norm", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None,
                   help="DP-GD step size (default 0.1); non-DP runs use 1/L")
    p.add_argument("--n_iters", type=int, default=100, help="DP-GD iterations")
    p.add_argument("--n_iters_nodp", type=int, default=1000,
                   help="iterations for custom non-private GD (currently logistic only); "
                        "non-private linear/ridge use scikit-learn and ignore this option")
    # sketch
    p.add_argument("--r_outer", type=int, nargs="+", default=None,
                   help="sketch sizes; default int(2.5*(m-1)) with m=d+1")
    p.add_argument("--ell", type=int, default=12)
    p.add_argument("--delta_mode", choices=["paper", "manual"], default="manual",
                   help="manual (default, original behaviour): use --delta_conv / --delta_samp as given, so "
                        "delta_DP = delta_conv + (1+e^eps)*delta_samp varies with eps. "
                        "paper: target delta_DP = min(1e-6, 0.01/n_train) (GaussMix paper, App. J); it "
                        "is split as delta_conv = delta_DP/2 and delta_samp = delta_DP/(2(1+e^eps)) so "
                        "that delta_conv + (1+e^eps)*delta_samp = delta_DP; this changes lambda")
    p.add_argument("--delta_conv", type=float, default=1e-6, help="only for --delta_mode manual")
    p.add_argument("--delta_samp", type=float, default=1e-6, help="only for --delta_mode manual")
    p.add_argument("--sketch_lam", type=float, default=None,
                   help="override the lambda found by the privacy search")
    p.add_argument("--sampler", choices=["paper","karney", "cks"], default="paper")
    p.add_argument("--sketch_dir", default="sketched_data",
                   help="where Z is saved as <dataset>_r<r_outer>.csv")
    p.add_argument("--reuse_sketch", action="store_true",
                   help="load a saved Z if one with identical settings exists")
    # misc
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_csv", default="results/dp_jlt_runs.csv",
                   help="sketch results are APPENDED to this CSV, one row per r_outer "
                        "(header written if the file is new)")
    return p.parse_args()


CSV_COLUMNS = ["dataset", "clip_status", "epsilon", "r_outer", "ell", "seed",
               "sketch_lambda", "accuracy", "train_mse", "test_mse"]


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return f"{v:.10g}" if isinstance(v, float) else v


def append_csv(path, rows, columns=CSV_COLUMNS):
    """Append dict rows to a CSV, writing the header if the file is new or empty."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    is_new = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if is_new:
            w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in columns})


def sketch_paths(args, r_outer):
    """sketched_data/<dataset>_r<r_outer>.csv (+ .json with the settings used)."""
    base = os.path.join(args.sketch_dir, f"{args.dataset}_r{r_outer}")
    return base + ".csv", base + ".json"


def same_meta(a, b):
    """True if a saved sketch was made with the same settings."""
    for k, v in a.items():
        if k not in b:
            return False
        if isinstance(v, float):
            if not np.isclose(v, b[k], rtol=1e-9):
                return False
        elif v != b[k]:
            return False
    return True


def eval_both(model, data):
    """Test metrics under their usual keys, training metrics under train_*."""
    res = evaluate(model, data["X_test"], data["y_test"],
                   data["labels_test"], data["task"])
    tr = evaluate(model, data["X_train"], data["y_train"],
                  data["labels_train"], data["task"])
    res.update({"train_" + k: v for k, v in tr.items()})
    return res


def fmt_metrics(res):
    """Two-line summary: train and test accuracy (classification) and MSE."""
    def one(prefix):
        parts = [f"{k}={res[prefix + k]:.8f}" for k in ("accuracy", "mse")
                 if prefix + k in res]
        return ", ".join(parts)
    return f"train: {one('train_')}\n  test:  {one('')}"


def run_baseline(args, data):
    t0 = time.time()
    model = Model(args.model_type, lam=args.lam, n_iters=args.n_iters_nodp)
    model.fit(data["X_train"], data["y_train"])
    print(f"  backend={model.backend_}")
    res = eval_both(model, data)
    res["model_backend"] = model.backend_
    res["time_s"] = time.time() - t0
    return res


def run_dp_gd(args, data):
    t0 = time.time()
    model = Model(args.model_type, lam=args.lam, dp=True,
                  epsilon=args.epsilon, delta=args.delta,
                  clip_norm=args.clip_norm, lr=args.lr,
                  n_iters=args.n_iters, seed=args.seed)
    y_fit = data["y_train"]
    if args.model_type == "logistic":
        # row clipping rescales y, so it is no longer two-valued; use its sign
        y_fit = binarize_labels(y_fit, thr=0.0)
    model.fit(data["X_train"], y_fit)
    res = eval_both(model, data)
    res.update(model_backend=model.backend_, sigma=model.sigma_,
               time_s=time.time() - t0)
    return res


def run_sketch(args, data, r_outer):
    t0 = time.time()
    A_train = data["A_train"]
    m = A_train.shape[1]

    if args.sketch_lam is not None:
        lam_sketch, info = args.sketch_lam, {}
    else:
        info = find_min_lambda(args.epsilon, r_outer, args.ell, m,
                               args.delta_conv, args.delta_samp)
        lam_sketch = info["min_lambda"]
    print(f"  r_outer={r_outer}, sketch lambda={lam_sketch:.8f}")

    # ---- form Z (or reuse a saved one), timing the sampling ----
    csv_path, meta_path = sketch_paths(args, r_outer)
    meta = {"dataset": args.dataset, "r_outer": r_outer, "sketch_lambda": lam_sketch,
            "ell": args.ell, "seed": args.seed, "sampler": args.sampler,
            "row_norm_bound": args.row_norm_bound, "test_frac": args.test_frac,
            "split_seed": args.split_seed, "shape": list(A_train.shape),
            "task": data["task"], "classes": args.classes}

    Z, loaded = None, False
    if args.reuse_sketch and os.path.isfile(csv_path) and os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        if same_meta(meta, old):
            Z = np.loadtxt(csv_path, delimiter=",", ndmin=2)
            time_z, loaded = old["time_Z_s"], True
            print(f"  loaded saved Z from {csv_path} "
                  f"(originally took {time_z:.1f}s to form)")
        else:
            print("  saved Z has different settings -> regenerating")

    if Z is None:
        t_z = time.perf_counter()
        Z = discrete_gaussian_jlt_fast(A_train, r_outer, lam_sketch, args.ell,
                                       seed=args.seed, sampler=args.sampler, delta_samp=args.delta_samp)
        time_z = time.perf_counter() - t_z
        print(f"  formed Z {Z.shape} in {time_z:.4f}s")
        os.makedirs(args.sketch_dir, exist_ok=True)
        np.savetxt(csv_path, Z, delimiter=",", fmt="%.17g")
        save_json({**meta, "time_Z_s": time_z}, meta_path)
        print(f"  saved Z -> {csv_path}")

    d = data["n_features"]
    X_sketch, y_sketch = Z[:, :d], Z[:, d:]               # y_sketch: (r, 1) or (r, k)
    if y_sketch.shape[1] == 1:
        y_sketch = y_sketch[:, 0]

    if args.model_type == "logistic":
        y_fit = binarize_labels(y_sketch, thr=0.0)
    else:
        y_fit = y_sketch

    model = Model(args.model_type, lam=args.lam, n_iters=args.n_iters_nodp)
    model.fit(X_sketch, y_fit)
    print(f"  fit backend={model.backend_}")
    res = eval_both(model, data)
    res.update(model_backend=model.backend_,
               r_outer=r_outer, sketch_lambda=lam_sketch,
               time_Z_s=time_z, Z_loaded=loaded, Z_path=csv_path,
               best_alpha=info.get("best_alpha"), delta_DP=info.get("delta_DP"),
               time_s=time.time() - t0)
    return res


def main():
    args = parse_args()
    X_raw, y_raw, task = load_dataset(args.dataset, args.data_dir,
                                      args.task, args.classes)
    print(f"dataset={args.dataset}, task={task}")
    if task != "binary" and args.model_type == "logistic":
        raise SystemExit(f"logistic regression is binary only (task is {task}); "
                         "use --model_type linear or ridge.")


    data = data_preprocess(X_raw, y_raw, dataset=args.dataset, test_frac=args.test_frac,
                           random_state=args.split_seed, row_norm_bound=args.row_norm_bound,
                           one_hot=(task == "multiclass"))
    data["task"] = task
    print(f"n_train={data['n_train']}, n_test={data['n_test']}, "
          f"n_features={data['n_features']}, n_targets={data['n_targets']}, "
          f"max_row_norm={data['max_row_norm']:.3f}")

    if args.delta_mode == "paper":
        delta_target = min(1e-6, 0.01 / data["n_train"])
        args.delta_conv = delta_target / 2
        args.delta_samp = delta_target / (2 * (1 + np.exp(args.epsilon)))
        print(f"delta_DP target={delta_target:.4g} -> delta_conv={args.delta_conv:.4g}, "
              f"delta_samp={args.delta_samp:.4g}")
    if args.delta is None:                      # DP-GD only
        args.delta = min(1e-6, 1 / data["n_train"] ** 2)

    # baseline and dp_gd are only printed; the sketch results go to --out_csv
    if "baseline" in args.methods:
        print("[baseline]")
        print("  " + fmt_metrics(run_baseline(args, data)))

    if "dp_gd" in args.methods:
        print("[dp_gd]")
        print("  " + fmt_metrics(run_dp_gd(args, data)))

    if "sketch" in args.methods:
        print("[sketch]")
        m = data["A_train"].shape[1]
        r_list = args.r_outer or [int(2.5 * (m - 1))]
        clip_status = "noclip" if np.isinf(args.row_norm_bound) else "clip"
        rows = []
        for r in r_list:
            res = run_sketch(args, data, r)
            print("  " + fmt_metrics(res))
            rows.append(dict(dataset=args.dataset, clip_status=clip_status,
                             epsilon=args.epsilon, r_outer=r, ell=args.ell, seed=args.seed,
                             sketch_lambda=res["sketch_lambda"], accuracy=res.get("accuracy"),
                             train_mse=res.get("train_mse"), test_mse=res.get("mse")))
        append_csv(args.out_csv, rows)
        print(f"appended {len(rows)} row(s) -> {args.out_csv}")


if __name__ == "__main__":
    main()