"""utils.py -- data loading, preprocessing, evaluation and misc helpers."""

import json
import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from scipy.special import expit
import scipy.linalg


# ======================================================================
# Data loading
# ======================================================================

def _read_csv(path):
    """Read a numeric CSV, skipping a header row if there is one."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path) as f:
        first = f.readline().strip().split(",")
    try:
        [float(v) for v in first]
        skip = 0
    except ValueError:
        skip = 1                                   # non-numeric first row = header
    return np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)


TASKS = ("auto", "binary", "multiclass", "regression")


def infer_task(y, max_classes=20):
    """Guess the task from the labels.

    2 distinct values                          -> "binary"
    integer-valued, <= max_classes distinct   -> "multiclass"
    anything else (continuous targets)         -> "regression"
    """
    u = np.unique(y)
    if len(u) < 2:
        raise ValueError("y has fewer than two distinct values.")
    if len(u) == 2:
        return "binary"
    if np.all(u == np.round(u)) and len(u) <= max_classes:
        return "multiclass"
    return "regression"


def load_dataset(name, data_dir="Data", task="auto", classes=None, random_state=42):
    """Load <data_dir>/<name>_x.csv and <data_dir>/<name>_y.csv.

    x: (n, d) numeric features.  y: (n,) one numeric column (labels or targets).
    A header row in either file is skipped automatically.

    task    : "auto" (see infer_task) | "binary" | "multiclass" | "regression"
    classes : optional list of label values to keep; all other rows are dropped
              (e.g. classes=[3, 8] to turn a 10-class problem into binary).

    Returns (X, y, task). For "binary", y is mapped to {-1, +1} (smaller label
    -> -1). For "multiclass", y keeps the original labels (one-hot encoding
    happens in data_preprocess). For "regression", y is returned unchanged.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")


    if name.lower() == "synthetic_mlp":
        rng = np.random.default_rng(random_state)

        # Set parameters
        n_samples = 2**13 + 2**11
        n_features = 2
        layer_sizes = [2**10, 2**10, 2**10]
        mu, sigma = 1, 1

        # Generate input features
        X = rng.lognormal(
            mean=mu,
            sigma=sigma,
            size=(n_samples, n_features)
        )

        # Initialize weights and biases
        theta = rng.normal(size=(layer_sizes[2], 1))

        weights = [
            rng.normal(size=(n_features, layer_sizes[0])),
            rng.normal(size=(layer_sizes[0], layer_sizes[1])),
            rng.normal(size=(layer_sizes[1], layer_sizes[2])),
            theta / np.linalg.norm(theta)
        ]

        biases = [
            0.001 * rng.normal(size=size)
            for size in layer_sizes + [1]
        ]

        # MLP forward pass
        layer_output = X

        for w, b in zip(weights[:-1], biases[:-1]):
            layer_output = expit(np.dot(layer_output, w) + b)

        output = np.dot(layer_output, weights[-1]) + biases[-1]

        # Generate noisy regression targets
        sigma_z = 0.1
        y = output.flatten() + sigma_z * rng.normal(size=n_samples)

        # Clip targets to [-1, 1]
        y = np.clip(y, -1.0, 1.0)

        # Use final hidden-layer representations as features
        X = layer_output

        # Random permutation
        p = rng.permutation(n_samples)
        X = X[p]
        y = y[p]

        if task == "auto":
            task = "regression"

    elif name.lower() == "synthetic_gaussian":
        n_samples = 2**13 + 2**11
        n_features = 2**10

        # Generate normalized ground-truth weight vector
        w_star = np.random.randn(n_features)
        w_star /= np.linalg.norm(w_star)

        # Generate low-rank covariance matrix
        P = np.random.normal(
            size=(n_features, int(n_features / 10))
        )

        Q, _ = scipy.linalg.qr(P, mode="economic")

        rank = int(n_features / 120)
        P = Q[:, :rank]

        Sigma = P @ P.T

        # Generate Gaussian features
        X = np.random.multivariate_normal(
            mean=np.zeros(n_features),
            cov=Sigma,
            size=n_samples
        )

        # Generate noisy regression targets
        sigma_z = 0.1
        Z_tot = np.random.uniform(
            low=-sigma_z,
            high=sigma_z,
            size=n_samples
        )

        y = X @ w_star + Z_tot

        # Clip target to [-1, 1]
        y = np.clip(y, -1.0, 1.0)

        # Random permutation
        p = np.random.permutation(n_samples)
        X = X[p]
        y = y[p]

        if task == "auto":
            task = "regression"



    else:
        X = _read_csv(os.path.join(data_dir, f"{name}_x.csv")).astype(float)
        y = _read_csv(os.path.join(data_dir, f"{name}_y.csv")).reshape(-1)


    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{name}_x has {X.shape[0]} rows but {name}_y has {y.shape[0]}.")

    if classes is not None:
        keep = np.isin(y, np.asarray(classes, dtype=float))
        if not keep.any():
            raise ValueError(f"no rows with labels in {list(classes)}.")
        X, y = X[keep], y[keep]

    if task == "auto":
        task = infer_task(y)

    if task == "binary":
        cls = np.unique(y)
        if len(cls) != 2:
            raise ValueError(f"binary task needs exactly 2 distinct labels, found "
                             f"{len(cls)}; use classes=[a, b] to pick two.")
        y = np.where(y == cls[1], 1.0, -1.0)
    elif task == "multiclass" and len(np.unique(y)) < 2:
        raise ValueError("multiclass task needs at least 2 distinct labels.")

    return X, y, task





# ======================================================================
# Labels / evaluation
# ======================================================================

def binarize_labels(y, thr=None):
    """Map a (standardized) two-valued target to {0,1}.

    thr defaults to the midpoint of the two unique values in y. For a
    sketched (continuous) target use thr=0.0, as in the original notebook.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    if thr is None:
        lo, hi = np.unique(y)
        thr = (lo + hi) / 2.0
    return (y > thr).astype(float)


def evaluate(model, X_test, y_test, labels_test=None, task=None):
    """Return dict with accuracy (classification) and/or MSE (linear/ridge).

    binary      : y_test is the standardized two-valued target. Regression
                  outputs are thresholded at the midpoint of the two class
                  values; logistic uses decision_function > 0.
    multiclass  : y_test is the one-hot matrix, labels_test the class indices;
                  prediction is the argmax over the k outputs. (linear/ridge)
    regression  : continuous target; only MSE is reported. (linear/ridge)

    task=None -> "multiclass" if labels_test is given, else "binary".
    """
    if task is None:
        task = "multiclass" if labels_test is not None else "binary"
    y_test = np.asarray(y_test, dtype=float)
    out = {}

    if task != "binary" and model.is_logistic:
        raise ValueError("Logistic regression supports binary tasks only.")

    if task == "regression":
        pred = model.predict(X_test)
        out["mse"] = float(np.mean((pred - y_test.reshape(pred.shape)) ** 2))
        return out

    if task == "multiclass":
        pred = model.predict(X_test)                          # (n, k)
        out["accuracy"] = float(np.mean(np.argmax(pred, axis=1) == labels_test))
        out["mse"] = float(np.mean((pred - y_test) ** 2))
        return out

    y_test = y_test.reshape(-1)
    y_bin = binarize_labels(y_test)
    if model.is_logistic:
        pred_bin = (model.decision_function(X_test) > 0).astype(float)
        out["accuracy"] = float(np.mean(pred_bin == y_bin))
    else:
        lo, hi = np.unique(y_test)
        thr = (lo + hi) / 2.0
        pred = model.predict(X_test)
        out["accuracy"] = float(np.mean((pred > thr).astype(float) == y_bin))
        out["mse"] = float(np.mean((pred - y_test) ** 2))
    return out


# ======================================================================
# Misc
# ======================================================================

def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=default)





# # ======================================================================
# # Preprocessing I   ----it did the column-wise standardization and one-hot encoding, and row-wise normalization.
# # ======================================================================

# def data_preprocess(X, y, test_frac=0.2, random_state=42, row_norm_bound=1.0,
#                     one_hot=False):
#     """
#     Tecator preprocessing following the GaussMix implementation.

#     1. Remove invalid targets.
#     2. Random train/test split.
#     3. Globally scale features using the maximum training-row L2 norm.
#        The same scaling factor is applied to training and test features.
#     4. Scale targets using the maximum absolute training target.
#        The same scaling factor is applied to training and test targets.
#     5. Construct the augmented training matrix [X | y].

#     Note:
#         - No feature-wise standardization.
#         - No individual row-wise normalization.
#         - No clipping of the augmented matrix.
#         - row_norm_bound controls the maximum training feature-row norm.
#           Use row_norm_bound=1.0 to match the original Tecator preprocessing.

#     Returned dictionary has the same format as the general preprocessing
#     function. one_hot is retained for interface compatibility, but
#     Tecator is a regression dataset, so one_hot=True is not supported.
#     """
#     X = np.asarray(X, dtype=float)
#     y = np.asarray(y, dtype=float).reshape(-1)

#     if X.ndim != 2 or len(y) != X.shape[0]:
#         raise ValueError("X must be (n_samples, n_features), aligned with y.")
#     if not 0 < test_frac < 1:
#         raise ValueError("test_frac must be between 0 and 1.")
#     if row_norm_bound <= 0:
#         raise ValueError("row_norm_bound must be positive.")
#     if one_hot:
#         raise ValueError("Tecator is a regression dataset; use one_hot=False.")

#     # 1. Remove invalid targets
#     valid = np.isfinite(y)
#     X, y = X[valid], y[valid]

#     # Also remove samples with non-finite features
#     valid_X = np.all(np.isfinite(X), axis=1)
#     X, y = X[valid_X], y[valid_X]

#     # 2. Random shuffle and train/test split
#     np.random.seed(random_state)
#     p = np.random.permutation(len(y))
#     X, y = X[p], y[p]

#     train_size = int((1 - test_frac) * len(y))

#     X_train = X[:train_size].copy()
#     X_test = X[train_size:].copy()
#     y_train = y[:train_size].copy()
#     y_test = y[train_size:].copy()

#     # 3. Global feature scaling
#     # Maximum training-row L2 norm is scaled to row_norm_bound.
#     max_train_row_norm = np.sqrt(np.max(np.sum(X_train**2, 1)))

#     if max_train_row_norm < 1e-12:
#         feature_scale = 1.0
#     else:
#         feature_scale = max_train_row_norm / row_norm_bound

#     X_train = X_train / feature_scale
#     X_test = X_test / feature_scale

#     # 4. Target scaling using maximum absolute training target
#     max_abs_y_train = np.max(np.abs(y_train))

#     if max_abs_y_train < 1e-12:
#         target_scale = 1.0
#     else:
#         target_scale = max_abs_y_train

#     y_train = y_train / target_scale
#     y_test = y_test / target_scale

#     # 5. Construct augmented training matrix (no additional clipping)
#     d = X_train.shape[1]
#     A_train = np.column_stack([X_train, y_train])

#     row_norms = np.linalg.norm(A_train, axis=1)

#     return {
#         "X_train": A_train[:, :d],
#         "y_train": A_train[:, d],
#         "A_train": A_train,
#         "X_test": X_test,
#         "y_test": y_test,
#         "labels_train": None,
#         "labels_test": None,
#         "classes": None,
#         "n_train": len(y_train),
#         "n_test": len(y_test),
#         "n_features": d,
#         "n_targets": 1,
#         "row_norm_bound": row_norm_bound,
#         "max_row_norm": float(np.max(row_norms)),
#     }



# ======================================================================
# Preprocessing II -- it did the one-hot encoding bas on regression, binary classification, and multiclass classification
# ======================================================================
# def data_preprocess(X, y, test_frac=0.2, random_state=42,
#                     row_norm_bound=1.0, one_hot=False):
#     """
#     General preprocessing for regression and classification datasets.

#     Supported tasks:
#         1. Regression:
#            - one_hot=False
#            - Continuous targets are scaled by max(abs(y_train)).
#            - Same target scaling is applied to test targets.

#         2. Binary classification:
#            - one_hot=False
#            - The two original classes are mapped to 0 and 1.
#            - Original labels are retained in labels_train/test.

#         3. Multiclass classification:
#            - one_hot=True
#            - Targets are converted to one-hot vectors.
#            - Original labels are retained in labels_train/test.

#     Feature preprocessing:
#         - Remove samples with invalid targets or features.
#         - Random train/test split.
#         - Globally scale features using the maximum training-row L2 norm.
#         - Apply the same feature scaling to training and test data.
#         - row_norm_bound=np.inf disables feature scaling.

#     The augmented training matrix is:
#         A_train = [X_train | y_train]

#     Note:
#         Regression targets are scaled, following the original Tecator
#         preprocessing. Classification labels are not scaled as regression
#         targets.
#     """

#     X = np.asarray(X, dtype=float)
#     y = np.asarray(y).reshape(-1)

#     if X.ndim != 2 or len(y) != X.shape[0]:
#         raise ValueError(
#             "X must be (n_samples, n_features), aligned with y."
#         )

#     if not 0 < test_frac < 1:
#         raise ValueError("test_frac must be between 0 and 1.")

#     if np.isnan(row_norm_bound) or row_norm_bound <= 0:
#         raise ValueError("row_norm_bound must be positive or np.inf.")

#     # ------------------------------------------------------------
#     # 1. Remove invalid samples
#     # ------------------------------------------------------------

#     valid_y = np.isfinite(y.astype(float))
#     valid_X = np.all(np.isfinite(X), axis=1)

#     valid = valid_y & valid_X

#     X = X[valid]
#     y = y[valid]

#     if len(y) < 2:
#         raise ValueError("Not enough valid samples.")

#     # ------------------------------------------------------------
#     # 2. Random train/test split
#     # ------------------------------------------------------------

#     rng = np.random.RandomState(random_state)
#     p = rng.permutation(len(y))

#     X = X[p]
#     y = y[p]

#     train_size = int((1 - test_frac) * len(y))

#     if train_size < 1 or train_size >= len(y):
#         raise ValueError("Invalid train/test split size.")

#     X_train = X[:train_size].copy()
#     X_test = X[train_size:].copy()

#     y_train_raw = y[:train_size].copy()
#     y_test_raw = y[train_size:].copy()

#     # ------------------------------------------------------------
#     # 3. Feature scaling
#     # ------------------------------------------------------------

#     max_train_row_norm = np.sqrt(
#         np.max(np.sum(X_train**2, axis=1))
#     )

#     if np.isinf(row_norm_bound):
#         feature_scale = 1.0

#     elif max_train_row_norm < 1e-12:
#         feature_scale = 1.0

#     else:
#         feature_scale = max_train_row_norm / row_norm_bound

#     X_train = X_train / feature_scale
#     X_test = X_test / feature_scale

#     # ------------------------------------------------------------
#     # 4. Target processing
#     # ------------------------------------------------------------

#     classes = np.unique(y_train_raw)

#     if one_hot:
#         # Multiclass classification
#         if len(classes) < 2:
#             raise ValueError(
#                 "Multiclass classification requires at least two classes."
#             )

#         class_to_idx = {
#             label: i for i, label in enumerate(classes)
#         }

#         # Ensure the test set contains only training classes.
#         if not np.all(np.isin(y_test_raw, classes)):
#             raise ValueError(
#                 "Test set contains a class absent from the training set."
#             )

#         y_train_idx = np.array(
#             [class_to_idx[v] for v in y_train_raw]
#         )
#         y_test_idx = np.array(
#             [class_to_idx[v] for v in y_test_raw]
#         )

#         y_train = np.eye(len(classes))[y_train_idx]
#         y_test = np.eye(len(classes))[y_test_idx]

#         labels_train = y_train_raw
#         labels_test = y_test_raw

#         target_scale = 1.0

#     elif len(classes) == 2:
#         # Binary classification
#         # Map the two original labels to 0 and 1.
#         class_to_idx = {
#             label: i for i, label in enumerate(classes)
#         }

#         if not np.all(np.isin(y_test_raw, classes)):
#             raise ValueError(
#                 "Test set contains a class absent from the training set."
#             )

#         y_train = np.array(
#             [class_to_idx[v] for v in y_train_raw],
#             dtype=float
#         )
#         y_test = np.array(
#             [class_to_idx[v] for v in y_test_raw],
#             dtype=float
#         )

#         labels_train = y_train_raw
#         labels_test = y_test_raw

#         target_scale = 1.0

#     else:
#         # Regression
#         y_train_raw = y_train_raw.astype(float)
#         y_test_raw = y_test_raw.astype(float)

#         max_abs_y_train = np.max(np.abs(y_train_raw))

#         if max_abs_y_train < 1e-12:
#             target_scale = 1.0
#         else:
#             target_scale = max_abs_y_train

#         y_train = y_train_raw / target_scale
#         y_test = y_test_raw / target_scale

#         labels_train = None
#         labels_test = None
#         classes = None

#     # ------------------------------------------------------------
#     # 5. Construct augmented training matrix
#     # ------------------------------------------------------------

#     if y_train.ndim == 1:
#         y_train_col = y_train.reshape(-1, 1)
#     else:
#         y_train_col = y_train

#     A_train = np.column_stack([X_train, y_train_col])

#     row_norms = np.linalg.norm(A_train, axis=1)

#     d = X_train.shape[1]

#     n_targets = (
#         y_train.shape[1] if y_train.ndim == 2 else 1
#     )

#     return {
#         "X_train": X_train,
#         "y_train": y_train,
#         "A_train": A_train,
#         "X_test": X_test,
#         "y_test": y_test,
#         "labels_train": labels_train,
#         "labels_test": labels_test,
#         "classes": classes,
#         "n_train": len(y_train),
#         "n_test": len(y_test),
#         "n_features": d,
#         "n_targets": n_targets,
#         "row_norm_bound": row_norm_bound,
#         "max_row_norm": float(np.max(row_norms)),
#         "feature_scale": float(feature_scale),
#         "target_scale": float(target_scale),
#     }



def data_preprocess(X, y, dataset, test_frac=0.2, random_state=42,
                    row_norm_bound=1.0, one_hot=False):
    """
    Dataset-specific preprocessing.

    Tecator:
        1. Global feature scaling based on maximum training-row L2 norm.
        2. Target scaling based on maximum absolute training target.
        3. No row-wise clipping of the augmented matrix.
        4. one_hot is not supported.

    Other datasets:
        1. Standardize features using training statistics.
        2. If one_hot=False, standardize scalar targets.
           If one_hot=True, convert targets to one-hot vectors.
        3. Apply row-wise L2 clipping to the augmented training matrix.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)

    dataset = dataset.lower()

    if X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError("X must be (n_samples, n_features), aligned with y.")
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1.")
    if row_norm_bound <= 0:
        raise ValueError("row_norm_bound must be positive.")

    # 1. Remove invalid samples
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[valid], y[valid]

    # 2. Random shuffle and train/test split
    np.random.seed(random_state)
    p = np.random.permutation(len(y))
    X, y = X[p], y[p]

    train_size = int((1 - test_frac) * len(y))

    X_train = X[:train_size].copy()
    X_test = X[train_size:].copy()
    y_train = y[:train_size].copy()
    y_test = y[train_size:].copy()

    labels_train = None
    labels_test = None
    classes = None

   
    if dataset == "tecator":
        one_hot = False

        # Global feature scaling
        max_train_row_norm = np.sqrt(np.max(np.sum(X_train**2, axis=1)))

        feature_scale = (
            max_train_row_norm / row_norm_bound
            if max_train_row_norm >= 1e-12 else 1.0
        )

        X_train /= feature_scale
        X_test /= feature_scale

        # Target scaling
        max_abs_y_train = np.max(np.abs(y_train))
        target_scale = max_abs_y_train if max_abs_y_train >= 1e-12 else 1.0

        y_train /= target_scale
        y_test /= target_scale

        # Construct augmented matrix (no additional clipping)
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])

    elif dataset == "mnist38":
        one_hot = False

        # Global feature scaling
        max_train_row_norm = np.sqrt(np.max(np.sum(X_train**2, axis=1)))

        feature_scale = (
            max_train_row_norm / row_norm_bound
            if max_train_row_norm >= 1e-12 else 1.0
        )

        X_train /= feature_scale
        X_test /= feature_scale

        # Target scaling
        max_abs_y_train = np.max(np.abs(y_train))
        target_scale = max_abs_y_train if max_abs_y_train >= 1e-12 else 1.0

        y_train /= target_scale
        y_test /= target_scale

        # Construct augmented matrix (no additional clipping)
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])


    elif dataset == "mnist":
        one_hot = True

        # Global feature scaling
        max_train_row_norm = np.sqrt(np.max(np.sum(X_train**2, axis=1)))

        feature_scale = (
            max_train_row_norm / row_norm_bound
            if max_train_row_norm >= 1e-12 else 1.0
        )

        X_train /= feature_scale
        X_test /= feature_scale

        # Target scaling
        max_abs_y_train = np.max(np.abs(y_train))
        target_scale = max_abs_y_train if max_abs_y_train >= 1e-12 else 1.0

        y_train /= target_scale
        y_test /= target_scale

        # Construct augmented matrix (no additional clipping)
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])

    elif dataset == "crime":
        """the crime dataset has done partial data_preprocess during data download.
        1. Standardize each feature using its mean and standard deviation computed over the entire dataset, before the train/test split.
        2. Filter samples using z >= 0.1 (env_partition=0.1).
        3. Split the filtered data into 80% training and 20% testing.
        """
        one_hot = False

        # Scale target by maximum absolute training target
        max_abs_y_train = np.max(np.abs(y_train))
        target_scale = (
            max_abs_y_train if max_abs_y_train >= 1e-12 else 1.0
        )

        y_train /= target_scale
        y_test /= target_scale

        # Construct augmented matrix [X | y]
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])


    elif dataset in ["california_housing","wine_white","wine_red","superconductivity"]:
        one_hot = False

        # Global feature scaling
        max_train_row_norm = np.sqrt(np.max(np.sum(X_train**2, axis=1)))

        feature_scale = (
            max_train_row_norm / row_norm_bound
            if max_train_row_norm >= 1e-12 else 1.0
        )

        X_train /= feature_scale
        X_test /= feature_scale

        # Target scaling
        max_abs_y_train = np.max(np.abs(y_train))
        target_scale = max_abs_y_train if max_abs_y_train >= 1e-12 else 1.0

        y_train /= target_scale
        y_test /= target_scale

        # Construct augmented matrix (no additional clipping)
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])

    

    # ==========================================================
    # synthetic datasets: no feature standardization, no target scaling, no row-wise clipping
    # ==========================================================
    elif dataset in ("synthetic_gaussian", "synthetic_mlp"):
        one_hot = False

        # Preserve original feature and target scales.
        # No feature standardization.
        # No target scaling.
        # No row-wise clipping.

        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])
        

    # ==========================================================
    # Other datasets: Standardization + optional one-hot + clipping
    # ==========================================================
    else:

        # Standardize features
        scaler_X = StandardScaler()
        X_train = scaler_X.fit_transform(X_train)
        X_test = scaler_X.transform(X_test)

        # Process targets
        if one_hot:
            classes = np.unique(y)

            class_to_index = {
                label: i for i, label in enumerate(classes)
            }

            labels_train = np.array(
                [class_to_index[label] for label in y_train]
            )
            labels_test = np.array(
                [class_to_index[label] for label in y_test]
            )

            # Convert targets to one-hot vectors
            eye = np.eye(len(classes))
            y_train = eye[labels_train]
            y_test = eye[labels_test]

        else:
            # Standardize scalar targets
            y_mean = np.mean(y_train)
            y_std = np.std(y_train)

            if y_std < 1e-12:
                y_std = 1.0

            y_train = (y_train - y_mean) / y_std
            y_test = (y_test - y_mean) / y_std

        # Construct augmented matrix
        d = X_train.shape[1]
        A_train = np.column_stack([X_train, y_train])

        # Row-wise L2 clipping (training data only)
        row_norms = np.linalg.norm(A_train, axis=1, keepdims=True)
        A_train *= np.minimum(
            1.0,
            row_norm_bound / np.maximum(row_norms, 1e-12)
        )



    return {
        "X_train": A_train[:, :d],
        "y_train": A_train[:, d:] if one_hot else A_train[:, d],
        "A_train": A_train,
        "X_test": X_test,
        "y_test": y_test,
        "labels_train": labels_train,
        "labels_test": labels_test,
        "classes": classes,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_features": d,
        "n_targets": A_train.shape[1] - d,
        "row_norm_bound": row_norm_bound,
        "max_row_norm": float(
            np.max(np.linalg.norm(A_train, axis=1))
        ),
    }
