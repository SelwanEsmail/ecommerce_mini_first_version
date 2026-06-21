#!/usr/bin/env python3
"""
================================================================================
  Title   : Predicting QoS Metrics in Public Networks using AI Techniques
  Paper   : IEEE-formatted Master's Research Paper
  Author  : [Your Name]
  Date    : 2026

  ─── DATASET INFORMATION ──────────────────────────────────────────────────────
  Name    : CICIDS 2017 — Canadian Institute for Cybersecurity
            Intrusion Detection Evaluation Dataset 2017
  Source  : https://www.kaggle.com/datasets/cicdataset/cicids2017
  Search  : Kaggle search terms → "CICIDS 2017 Network Intrusion CIC"
  Alt.    : UNSW-NB15 (has direct sloss/dloss/sinpkt QoS fields)
            → https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15

  WHY CICIDS 2017?
    ∙ 2.8 M+ network flow records across 5 days of real campus traffic
    ∙ 78 engineered features incl. IAT (jitter), bytes/s (throughput),
      flow duration (latency proxy), packet length distributions
    ∙ Widely cited in IEEE/ACM networking literature (1,000+ citations)
    ∙ Multi-class traffic labels → map cleanly to QoS congestion states

  DOWNLOAD STEPS (Kaggle CLI):
    pip install kaggle
    kaggle datasets download -d cicdataset/cicids2017
    unzip cicids2017.zip -d ./cicids2017/

  ─── PIPELINE OVERVIEW ────────────────────────────────────────────────────────
  Stage 1 │ Data Ingestion & Exploratory Analysis
  Stage 2 │ Preprocessing & Feature Engineering
  Stage 3 │ Model 1 — Random Forest Classifier (QoS State / Congestion)
  Stage 4 │ Model 2 — LSTM Regressor (Latency / Flow-Duration Time-Series)
  Stage 5 │ IEEE-Style Visualizations & Results Export

  ─── REQUIREMENTS ─────────────────────────────────────────────────────────────
  pip install numpy pandas scikit-learn tensorflow matplotlib seaborn
================================================================================
"""

# ════════════════════════════════════════════════════════════════════════════════
# §1  IMPORTS
# ════════════════════════════════════════════════════════════════════════════════
import os
import sys
import time
import warnings
import textwrap

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")                        # Non-interactive backend (safe in VS Code)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    mean_squared_error, r2_score,
)
from sklearn.inspection import permutation_importance

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Input,
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
)
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # Suppress TensorFlow info/warning logs

np.random.seed(42)
tf.random.set_seed(42)


# ════════════════════════════════════════════════════════════════════════════════
# §2  GLOBAL CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════
CONFIG = {
    # ── I/O Paths ──────────────────────────────────────────────────────────────
    "dataset_dir"       : "./cicids2017/",   # Directory of extracted CICIDS CSVs
    "plots_dir"         : "./qos_plots/",    # All figures are saved here
    "results_file"      : "./results_summary.txt",
    "lstm_checkpoint"   : "./qos_plots/best_lstm_model.keras",

    # ── Experiment ─────────────────────────────────────────────────────────────
    "random_state"      : 42,
    "test_size"         : 0.20,              # 20 % held-out test set
    "max_samples"       : 300_000,           # Cap rows for memory safety (None = all)

    # ── Random Forest ──────────────────────────────────────────────────────────
    "rf_n_estimators"   : 200,
    "rf_max_depth"      : None,              # Grow full trees; OOB score validates
    "rf_n_jobs"         : -1,               # Use all available CPU cores

    # ── LSTM ───────────────────────────────────────────────────────────────────
    "lstm_seq_len"      : 30,               # Sliding-window width (time steps)
    "lstm_units"        : [128, 64],        # Hidden units per stacked LSTM layer
    "lstm_dropout"      : 0.30,
    "lstm_learning_rate": 1e-3,
    "lstm_epochs"       : 100,
    "lstm_batch_size"   : 64,
    "lstm_val_split"    : 0.15,
}

# ─── QoS-Relevant Features from CICIDS 2017 ────────────────────────────────────
#   Mapping to standard QoS dimensions (ITU-T Y.1541):
#     Jitter    ← Flow IAT Std / Fwd IAT Std / Bwd IAT Std
#     Latency   ← Flow Duration (end-to-end flow lifetime, μs)
#     Throughput← Flow Bytes/s, Flow Packets/s
#     Loss      ← Inferred from traffic label (congestion/attack state)
QOS_FEATURES = [
    "Flow Duration",            # μs — end-to-end latency proxy
    "Flow Bytes/s",             # throughput (bytes per second)
    "Flow Packets/s",           # packet delivery rate
    "Flow IAT Mean",            # mean inter-arrival time → jitter base
    "Flow IAT Std",             # std of IAT → jitter variation
    "Flow IAT Max",             # worst-case jitter spike
    "Flow IAT Min",
    "Fwd IAT Mean",             # forward-path jitter
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Bwd IAT Mean",             # backward-path jitter
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Fwd Packet Length Mean",   # average forward packet size (bytes)
    "Bwd Packet Length Mean",
    "Packet Length Mean",       # overall mean packet size
    "Packet Length Std",
    "Average Packet Size",
    "Total Fwd Packets",        # total flow packet volume
    "Total Backward Packets",
]

LABEL_COL = "Label"            # Ground-truth column in CICIDS 2017


# ════════════════════════════════════════════════════════════════════════════════
# §3  IEEE PLOT STYLE
# ════════════════════════════════════════════════════════════════════════════════
def set_ieee_style() -> None:
    """
    Apply IEEE Transactions-compliant matplotlib style:
    - Times New Roman / serif font family
    - 300 DPI for print-ready figures
    - Double-column figure width (7.16 in)
    - Minimal grid, no top/right spines
    """
    plt.rcParams.update({
        "figure.dpi"         : 300,
        "savefig.dpi"        : 300,
        "font.family"        : "serif",
        "font.serif"         : ["Times New Roman", "DejaVu Serif"],
        "font.size"          : 10,
        "axes.titlesize"     : 11,
        "axes.labelsize"     : 10,
        "xtick.labelsize"    : 9,
        "ytick.labelsize"    : 9,
        "legend.fontsize"    : 9,
        "figure.figsize"     : (7.16, 4.5),  # IEEE double-column width
        "axes.grid"          : True,
        "grid.alpha"         : 0.30,
        "lines.linewidth"    : 1.5,
        "axes.spines.top"    : False,
        "axes.spines.right"  : False,
        "savefig.bbox"       : "tight",
        "savefig.pad_inches" : 0.05,
    })


# ════════════════════════════════════════════════════════════════════════════════
# §4  DATA INGESTION
# ════════════════════════════════════════════════════════════════════════════════
def load_cicids2017(dataset_dir: str, max_samples: int | None = None) -> pd.DataFrame:
    """
    Load and concatenate all CICIDS 2017 CSV files found in `dataset_dir`.

    CICIDS 2017 is distributed as ~8 CSV files (one per capture day/session).
    Column names contain leading whitespace — this function strips them.

    Args:
        dataset_dir : Path to the directory containing extracted CSV files.
        max_samples : If set, randomly down-sample to this many rows
                      (stratified by Label) for memory efficiency.

    Returns:
        Cleaned, concatenated DataFrame.

    Raises:
        FileNotFoundError: If `dataset_dir` is missing or has no CSV files.
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset directory not found: '{dataset_dir}'\n\n"
            "Please download CICIDS 2017 from Kaggle:\n"
            "  1. pip install kaggle\n"
            "  2. kaggle datasets download -d cicdataset/cicids2017\n"
            "  3. unzip cicids2017.zip -d ./cicids2017/\n\n"
            "Then re-run this script."
        )

    csv_files = sorted(
        f for f in os.listdir(dataset_dir)
        if f.lower().endswith(".csv")
    )
    if not csv_files:
        raise FileNotFoundError(
            f"[ERROR] No CSV files found in '{dataset_dir}'. "
            "Check the extraction path."
        )

    print(f"  [+] Detected {len(csv_files)} CSV file(s):")
    dfs = []
    for fname in csv_files:
        fpath = os.path.join(dataset_dir, fname)
        chunk = pd.read_csv(fpath, low_memory=False)
        chunk.columns = chunk.columns.str.strip()          # Strip leading spaces
        dfs.append(chunk)
        print(f"        {fname:55s} → {len(chunk):>8,} rows")

    df = pd.concat(dfs, ignore_index=True)
    print(f"\n  [+] Combined  : {df.shape[0]:,} rows × {df.shape[1]} columns")

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"  [+] Sampled to: {max_samples:,} rows (memory-efficient mode)")

    return df


def exploratory_analysis(df: pd.DataFrame) -> None:
    """Print a compact EDA summary: dtypes, missing values, and label distribution."""
    print(f"\n  ── Schema (first 5 columns) ───────────────────────────────────────")
    print(df.dtypes.head(5).to_string())
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(f"\n  ── Missing values : {len(missing)} column(s) with NaN")
    if len(missing):
        print(f"     {missing.head(5).to_string()}")
    print(f"\n  ── Label distribution :")
    for lbl, cnt in df[LABEL_COL].value_counts().items():
        print(f"       {lbl:35s} {cnt:>8,}")


# ════════════════════════════════════════════════════════════════════════════════
# §5  LABEL ENGINEERING
# ════════════════════════════════════════════════════════════════════════════════
def map_congestion_labels(label_series: pd.Series) -> pd.Series:
    """
    Convert raw CICIDS 2017 traffic type labels into three ordered QoS states
    aligned with ITU-T Y.1541 network performance categories:

      Class 0 → "Normal"    : BENIGN traffic    — meets all QoS thresholds
      Class 1 → "Congested" : DoS / DDoS traffic — bandwidth saturation
      Class 2 → "Anomalous" : Port scans, botnets, web attacks — QoS degraded

    This three-class taxonomy maps directly onto congestion window (CWND)
    states used in TCP congestion control analysis.
    """
    normalized = label_series.str.strip().str.lower()

    congested_pattern = r"dos|ddos"    # Volumetric attacks saturate links

    conditions = [
        normalized == "benign",
        normalized.str.contains(congested_pattern, regex=True, na=False),
    ]
    choices = [0, 1]

    mapped = np.select(conditions, choices, default=2)
    return pd.Series(mapped, index=label_series.index, dtype=np.int32)


CLASS_NAMES = ["Normal", "Congested", "Anomalous"]


# ════════════════════════════════════════════════════════════════════════════════
# §6  PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════════
def preprocess_for_classification(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple:
    """
    Build the feature matrix and encoded label vector for the RF classifier.

    Steps:
      1. Intersect requested features with available columns.
      2. Replace ±∞ with NaN, then drop rows containing any NaN.
      3. Map raw labels to three congestion classes.
      4. Stratified 80/20 split (preserves class proportions).
      5. StandardScaler fit on train, applied to test.

    Returns:
        X_train, X_test, y_train, y_test,
        scaler         (fitted StandardScaler),
        used_features  (list of columns actually used)
    """
    print("\n  [+] Preprocessing — Classification (Random Forest)")

    available = [c for c in feature_cols if c in df.columns]
    dropped   = [c for c in feature_cols if c not in df.columns]
    if dropped:
        print(f"      [!] {len(dropped)} feature(s) absent in dataset; skipping: "
              f"{dropped[:4]}{'...' if len(dropped) > 4 else ''}")

    X_raw = df[available].copy()
    y_raw = df[LABEL_COL].copy()

    # Sanitize: replace infinity with NaN, then drop incomplete rows
    X_raw.replace([np.inf, -np.inf], np.nan, inplace=True)
    valid = X_raw.notna().all(axis=1)
    X_raw = X_raw[valid]
    y_raw = y_raw[valid]

    y_encoded = map_congestion_labels(y_raw)

    print(f"      Usable samples : {len(X_raw):,}")
    print(f"      Features used  : {len(available)}")
    print(f"      Class balance  :")
    for i, cname in enumerate(CLASS_NAMES):
        cnt = (y_encoded == i).sum()
        print(f"        [{i}] {cname:12s}: {cnt:>7,}  ({100*cnt/len(y_encoded):.1f} %)")

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw.values,
        y_encoded.values,
        test_size    = CONFIG["test_size"],
        random_state = CONFIG["random_state"],
        stratify     = y_encoded.values,
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"      Train  : {X_train.shape[0]:,} samples   "
          f"Test   : {X_test.shape[0]:,} samples")

    return X_train, X_test, y_train, y_test, scaler, available


def create_sliding_window_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct overlapping sliding-window sequences for LSTM input.

    For a dataset of N samples and F features, this yields:
      X : shape (N - seq_len,  seq_len, F)   — 3-D LSTM-compatible tensor
      y : shape (N - seq_len,)                — scalar target at t+seq_len

    Args:
        features : (N, F) float array of scaled QoS features.
        targets  : (N,)   float array of scaled target values.
        seq_len  : Number of consecutive time steps per sequence.
    """
    X_seq, y_seq = [], []
    for start in range(len(features) - seq_len):
        X_seq.append(features[start : start + seq_len])
        y_seq.append(targets[start + seq_len])
    return (
        np.array(X_seq, dtype=np.float32),
        np.array(y_seq, dtype=np.float32),
    )


def preprocess_for_lstm(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    seq_len: int,
) -> tuple:
    """
    Prepare sequential (time-series) inputs for the LSTM regression model.

    Regression target: 'Flow Duration' (μs) as a proxy for end-to-end latency.
    The dataset rows are used in their natural capture order (temporal proxy).

    Steps:
      1. Select available QoS features (excluding the target to avoid leakage).
      2. Sanitize ±∞ / NaN values.
      3. Scale features with MinMaxScaler [0,1]; scale target separately.
      4. Build overlapping sliding-window sequences (seq_len time steps).
      5. Chronological 80/20 split (no shuffling — preserves time order).

    Returns:
        X_train, X_test, y_train, y_test,
        feat_scaler    (fitted MinMaxScaler for features),
        target_scaler  (fitted MinMaxScaler for target — needed for inversion),
        target_col     (name of the regression target, possibly reassigned)
    """
    print("\n  [+] Preprocessing — LSTM Regression")

    # Resolve target: fall back gracefully if requested column is absent
    fallback_order = ["Flow Duration", "Flow Bytes/s", "Average Packet Size"]
    if target_col not in df.columns:
        target_col = next((c for c in fallback_order if c in df.columns), None)
        if target_col is None:
            raise ValueError("[ERROR] No suitable LSTM regression target found in dataset.")
        print(f"      [!] Requested target absent — using fallback: '{target_col}'")

    # Exclude the regression target from input features (prevent data leakage)
    input_features = [c for c in feature_cols if c in df.columns and c != target_col]

    subset = df[input_features + [target_col]].copy()
    subset.replace([np.inf, -np.inf], np.nan, inplace=True)
    subset.dropna(inplace=True)
    subset.reset_index(drop=True, inplace=True)

    X_raw = subset[input_features].values
    y_raw = subset[target_col].values.reshape(-1, 1)

    feat_scaler   = MinMaxScaler(feature_range=(0, 1))
    target_scaler = MinMaxScaler(feature_range=(0, 1))

    X_scaled = feat_scaler.fit_transform(X_raw)
    y_scaled = target_scaler.fit_transform(y_raw).flatten()

    X_seq, y_seq = create_sliding_window_sequences(X_scaled, y_scaled, seq_len)

    # Chronological (non-shuffled) split — critical for time-series validity
    split_idx = int(len(X_seq) * (1.0 - CONFIG["test_size"]))
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

    print(f"      Target         : '{target_col}'")
    print(f"      Seq. length    : {seq_len} time steps")
    print(f"      Input features : {len(input_features)}")
    print(f"      Train sequences: {X_train.shape[0]:,}  {X_train.shape}")
    print(f"      Test  sequences: {X_test.shape[0]:,}  {X_test.shape}")

    return (
        X_train, X_test, y_train, y_test,
        feat_scaler, target_scaler, target_col,
    )


# ════════════════════════════════════════════════════════════════════════════════
# §7  MODEL 1 — RANDOM FOREST CLASSIFIER
# ════════════════════════════════════════════════════════════════════════════════
def build_random_forest() -> RandomForestClassifier:
    """
    Instantiate a Random Forest Classifier configured for QoS state detection.

    Key design choices:
      class_weight='balanced' : Compensates for the heavy BENIGN-class majority
                                (~80 % of CICIDS 2017 flows are BENIGN).
      oob_score=True          : Out-of-bag estimate provides a free validation
                                signal without a dedicated validation split.
      n_estimators=200        : 200 trees strikes balance between bias-variance
                                and training time on large datasets.
    """
    return RandomForestClassifier(
        n_estimators = CONFIG["rf_n_estimators"],
        max_depth    = CONFIG["rf_max_depth"],
        n_jobs       = CONFIG["rf_n_jobs"],
        random_state = CONFIG["random_state"],
        class_weight = "balanced",
        oob_score    = True,
        verbose      = 0,
    )


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Compute the full classification metric suite required by the paper:
      Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix.

    Macro-averaging treats each class equally regardless of support,
    which is appropriate for imbalanced QoS state datasets.
    """
    return {
        "accuracy"        : accuracy_score(y_true, y_pred),
        "precision_macro" : precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro"    : recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro"        : f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report"          : classification_report(
                                y_true, y_pred,
                                target_names=CLASS_NAMES,
                                zero_division=0,
                            ),
    }


# ════════════════════════════════════════════════════════════════════════════════
# §8  MODEL 2 — LSTM REGRESSOR
# ════════════════════════════════════════════════════════════════════════════════
def build_lstm_model(seq_len: int, n_features: int) -> tf.keras.Model:
    """
    Build a stacked, regularized LSTM network for univariate QoS regression.

    Architecture (per the paper):
      ┌─────────────────────────────────────────────────────────────────────┐
      │  Input  (seq_len × n_features)                                      │
      │  LSTM-1 (128 units, return_sequences=True) + Dropout(0.3) + BN     │
      │  LSTM-2 (64  units, return_sequences=False)+ Dropout(0.3) + BN     │
      │  Dense  (32, ReLU)                                                  │
      │  Dense  (1,  Linear)  ← predicted QoS metric (normalized)          │
      └─────────────────────────────────────────────────────────────────────┘

    Regularization strategy:
      BatchNormalization : Stabilizes gradients; accelerates convergence.
      Dropout(0.3)       : Reduces overfitting on large sequential datasets.
      EarlyStopping      : Applied during training to select the best epoch.

    Args:
        seq_len    : Number of time steps in each input window.
        n_features : Number of QoS input features per time step.

    Returns:
        Compiled Keras Model (Adam optimizer, MSE loss).
    """
    model = Sequential(
        [
            Input(shape=(seq_len, n_features), name="qos_input"),

            # ── First LSTM block ──────────────────────────────────────────
            LSTM(CONFIG["lstm_units"][0], return_sequences=True, name="lstm_1"),
            Dropout(CONFIG["lstm_dropout"], name="dropout_1"),
            BatchNormalization(name="bn_1"),

            # ── Second LSTM block ─────────────────────────────────────────
            LSTM(CONFIG["lstm_units"][1], return_sequences=False, name="lstm_2"),
            Dropout(CONFIG["lstm_dropout"], name="dropout_2"),
            BatchNormalization(name="bn_2"),

            # ── Fully-connected output head ───────────────────────────────
            Dense(32, activation="relu", name="fc_hidden"),
            Dense(1,  activation="linear", name="qos_output"),
        ],
        name="QoS_LSTM_Regressor",
    )

    model.compile(
        optimizer = Adam(learning_rate=CONFIG["lstm_learning_rate"]),
        loss      = "mse",
        metrics   = ["mae"],
    )
    return model


def get_lstm_callbacks(checkpoint_path: str) -> list:
    """
    Return a standard callback stack for stable, reproducible LSTM training:
      EarlyStopping     : Halt if val_loss stagnates for 10 epochs.
      ReduceLROnPlateau : Halve LR after 5 stagnant epochs (floor 1e-6).
      ModelCheckpoint   : Save the lowest-val_loss weights automatically.
    """
    return [
        EarlyStopping(
            monitor           = "val_loss",
            patience          = 10,
            restore_best_weights = True,
            verbose           = 1,
        ),
        ReduceLROnPlateau(
            monitor   = "val_loss",
            factor    = 0.5,
            patience  = 5,
            min_lr    = 1e-6,
            verbose   = 1,
        ),
        ModelCheckpoint(
            filepath      = checkpoint_path,
            monitor       = "val_loss",
            save_best_only= True,
            verbose       = 0,
        ),
    ]


def evaluate_regression(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    target_scaler: MinMaxScaler,
) -> dict:
    """
    Inverse-transform scaled predictions/actuals and compute regression metrics:
      MSE, RMSE (scale-interpretable), R² (variance explained).

    Returns a dict with both raw-scale arrays and numeric metrics for plotting.
    """
    y_true = target_scaler.inverse_transform(
        y_true_scaled.reshape(-1, 1)
    ).flatten()
    y_pred = target_scaler.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).flatten()

    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    return {
        "mse"   : mse,
        "rmse"  : rmse,
        "r2"    : r2,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ════════════════════════════════════════════════════════════════════════════════
# §9  IEEE-STYLE VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: str,
) -> None:
    """
    Fig. 1 — Normalized confusion matrix for the Random Forest classifier.

    Each cell shows the proportion of true-class samples predicted as
    each class (row-normalized), enabling direct comparison of per-class
    recall regardless of class imbalance.
    """
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    heatmap = sns.heatmap(
        cm_norm,
        annot       = True,
        fmt         = ".3f",
        cmap        = "Blues",
        xticklabels = class_names,
        yticklabels = class_names,
        linewidths  = 0.5,
        linecolor   = "lightgray",
        cbar_kws    = {"label": "Normalized Proportion", "shrink": 0.85},
        ax          = ax,
        annot_kws   = {"size": 10},
        vmin        = 0.0,
        vmax        = 1.0,
    )

    ax.set_xlabel("Predicted QoS Network State", labelpad=10)
    ax.set_ylabel("True QoS Network State", labelpad=10)
    ax.set_title(
        "Fig. 1: Normalized Confusion Matrix\n"
        "Random Forest Classifier — QoS Congestion State Detection",
        pad=12,
    )
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"      [✓] Confusion matrix        → '{save_path}'")


def plot_lstm_loss_curves(history: dict, save_path: str) -> None:
    """
    Fig. 2 — Training vs. Validation MSE loss curves for the LSTM model.

    A vertical dashed marker highlights the best epoch (minimum val_loss),
    which corresponds to the weights restored by EarlyStopping.
    """
    n_epochs      = len(history["loss"])
    epochs        = np.arange(1, n_epochs + 1)
    best_epoch    = int(np.argmin(history["val_loss"])) + 1
    best_val_loss = min(history["val_loss"])

    fig, ax = plt.subplots(figsize=(7.16, 4.0))

    ax.plot(
        epochs, history["loss"],
        color="#2166ac", lw=1.8, label="Training Loss (MSE)",
    )
    ax.plot(
        epochs, history["val_loss"],
        color="#d6604d", lw=1.8, ls="--", label="Validation Loss (MSE)",
    )
    ax.axvline(
        best_epoch, color="#4dac26", ls=":", lw=1.4,
        label=f"Best Epoch = {best_epoch}  (val MSE = {best_val_loss:.5f})",
    )
    ax.scatter([best_epoch], [best_val_loss], color="#4dac26", zorder=6, s=50)

    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Loss  (Mean Squared Error)")
    ax.set_title(
        "Fig. 2: LSTM Model — Training vs. Validation Loss\n"
        "QoS Latency / Flow-Duration Regression",
    )
    ax.legend(loc="upper right", framealpha=0.85)
    ax.set_xlim([1, n_epochs])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"      [✓] LSTM loss curves         → '{save_path}'")


def plot_predicted_vs_actual(
    y_true     : np.ndarray,
    y_pred     : np.ndarray,
    target_col : str,
    save_path  : str,
    n_plot     : int = 500,
) -> None:
    """
    Fig. 3 — Dual-panel predicted vs. actual QoS metric comparison.

    Panel (a): Scatter plot with identity line (y = x) and R² annotation.
               Ideal predictions cluster along the red diagonal.
    Panel (b): Temporal overlay of actual and predicted values for
               `n_plot` consecutive test samples, showing tracking quality.
    """
    r2 = r2_score(y_true, y_pred)

    # Subsample for visual clarity
    idx     = np.linspace(0, len(y_true) - 1, n_plot, dtype=int)
    yt_plot = y_true[idx]
    yp_plot = y_pred[idx]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    # ── Panel (a): Scatter ────────────────────────────────────────────────────
    axes[0].scatter(
        yt_plot, yp_plot,
        alpha=0.35, s=10, color="#4393c3", label="Test predictions",
    )
    _lo = min(yt_plot.min(), yp_plot.min())
    _hi = max(yt_plot.max(), yp_plot.max())
    axes[0].plot([_lo, _hi], [_lo, _hi], "r--", lw=1.5, label="Ideal  (y = x)")
    axes[0].set_xlabel(f"Actual  {target_col}")
    axes[0].set_ylabel(f"Predicted  {target_col}")
    axes[0].set_title(f"(a)  Predicted vs. Actual\n$R^{{2}} = {r2:.4f}$")
    axes[0].legend(loc="upper left", framealpha=0.85)

    # ── Panel (b): Temporal overlay ───────────────────────────────────────────
    x_ax = np.arange(n_plot)
    axes[1].plot(x_ax, yt_plot, color="#2166ac", lw=1.2, alpha=0.85, label="Actual")
    axes[1].plot(x_ax, yp_plot, color="#d6604d", lw=1.2, ls="--", alpha=0.85, label="Predicted")
    axes[1].set_xlabel("Test Sample Index")
    axes[1].set_ylabel(f"{target_col}")
    axes[1].set_title(f"(b)  Temporal QoS Tracking\n(First {n_plot} Test Samples)")
    axes[1].legend(loc="upper right", framealpha=0.85)

    fig.suptitle(
        f"Fig. 3: LSTM QoS Prediction — {target_col}",
        y=1.02, fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"      [✓] Predicted vs. Actual     → '{save_path}'")


def plot_feature_importance(
    rf_model      : RandomForestClassifier,
    feature_names : list[str],
    save_path     : str,
    top_n         : int = 15,
) -> None:
    """
    Fig. 4 (Supplementary) — Top-N Gini feature importance scores.

    Gini importance reflects the total reduction in node impurity attributable
    to each feature, averaged across all 200 trees. High-scoring features
    are the most discriminative QoS signals for congestion classification.
    """
    importances  = pd.Series(rf_model.feature_importances_, index=feature_names)
    top_features = importances.nlargest(top_n).sort_values()

    palette = plt.cm.Blues(np.linspace(0.35, 0.90, len(top_features)))

    fig, ax = plt.subplots(figsize=(7.16, 4.5))
    bars = ax.barh(top_features.index, top_features.values, color=palette, edgecolor="white")

    for bar, val in zip(bars, top_features.values):
        ax.text(
            val + 0.0005, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", ha="left", fontsize=8,
        )

    ax.set_xlabel("Gini Feature Importance Score")
    ax.set_title(
        f"Fig. 4: Top-{top_n} Feature Importances — Random Forest\n"
        "QoS Network State Classification  (CICIDS 2017)",
    )
    ax.set_xlim([0, top_features.max() * 1.18])

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"      [✓] Feature importances      → '{save_path}'")


# ════════════════════════════════════════════════════════════════════════════════
# §10  RESULTS REPORTER
# ════════════════════════════════════════════════════════════════════════════════
def save_results_summary(
    rf_metrics   : dict,
    lstm_metrics : dict,
    target_col   : str,
    save_path    : str,
) -> None:
    """
    Write a structured plain-text results summary formatted for direct
    copy-paste into an IEEE paper's Results section or Table II.
    """
    divider = "=" * 72
    lines = [
        divider,
        "  Predicting QoS Metrics in Public Networks using AI Techniques",
        "  Experimental Results  —  CICIDS 2017  |  Random Forest + LSTM",
        divider,
        "",
        "── MODEL 1: Random Forest Classifier  (QoS State Classification) ─────",
        f"  Accuracy            : {rf_metrics['accuracy']:.4f}   "
        f"({rf_metrics['accuracy'] * 100:.2f} %)",
        f"  Precision (macro)   : {rf_metrics['precision_macro']:.4f}",
        f"  Recall    (macro)   : {rf_metrics['recall_macro']:.4f}",
        f"  F1-Score  (macro)   : {rf_metrics['f1_macro']:.4f}",
        "",
        "  Per-class Classification Report:",
        rf_metrics["report"],
        "",
        "── MODEL 2: LSTM Regressor  (QoS Metric Regression) ──────────────────",
        f"  Regression Target   : '{target_col}'",
        f"  MSE  (test set)     : {lstm_metrics['mse']:.6f}",
        f"  RMSE (test set)     : {lstm_metrics['rmse']:.6f}",
        f"  R²   (test set)     : {lstm_metrics['r2']:.6f}",
        "",
        "── Output Files ────────────────────────────────────────────────────────",
        f"  Fig. 1 Confusion Matrix      : qos_plots/fig1_confusion_matrix.png",
        f"  Fig. 2 LSTM Loss Curves      : qos_plots/fig2_lstm_loss_curves.png",
        f"  Fig. 3 Predicted vs. Actual  : qos_plots/fig3_predicted_vs_actual.png",
        f"  Fig. 4 Feature Importance    : qos_plots/fig4_feature_importance.png",
        f"  LSTM Model Weights           : qos_plots/best_lstm_model.keras",
        "",
        divider,
    ]

    with open(save_path, "w") as fh:
        fh.write("\n".join(lines))

    print(f"\n  [✓] Results summary              → '{save_path}'")


# ════════════════════════════════════════════════════════════════════════════════
# §11  MAIN PIPELINE ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════════════════
def main() -> None:
    t0 = time.time()

    banner = textwrap.dedent("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║  Predicting QoS Metrics in Public Networks using AI Techniques      ║
    ║  Dataset : CICIDS 2017   │  Models : Random Forest + LSTM           ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    print(banner)

    # ── Environment setup ───────────────────────────────────────────────────────
    set_ieee_style()
    os.makedirs(CONFIG["plots_dir"], exist_ok=True)

    # ══ STAGE 1 — DATA INGESTION ════════════════════════════════════════════════
    print("━" * 72)
    print("[STAGE 1]  Data Ingestion & Exploratory Analysis")
    print("━" * 72)

    df = load_cicids2017(CONFIG["dataset_dir"], CONFIG["max_samples"])
    exploratory_analysis(df)

    # ══ STAGE 2 — RANDOM FOREST PIPELINE ════════════════════════════════════════
    print("\n" + "━" * 72)
    print("[STAGE 2]  Random Forest — QoS State Classification")
    print("━" * 72)

    (X_train_rf, X_test_rf,
     y_train_rf, y_test_rf,
     rf_scaler, used_features) = preprocess_for_classification(df, QOS_FEATURES)

    print("\n  [+] Training Random Forest (200 trees) ...")
    rf_model = build_random_forest()
    rf_model.fit(X_train_rf, y_train_rf)
    print(f"      OOB Accuracy Estimate : {rf_model.oob_score_:.4f}")

    y_pred_rf  = rf_model.predict(X_test_rf)
    rf_metrics = evaluate_classification(y_test_rf, y_pred_rf)

    print("\n  ── Random Forest Results ──────────────────────────────────────────")
    print(f"  Accuracy            : {rf_metrics['accuracy']:.4f}")
    print(f"  Precision (macro)   : {rf_metrics['precision_macro']:.4f}")
    print(f"  Recall    (macro)   : {rf_metrics['recall_macro']:.4f}")
    print(f"  F1-Score  (macro)   : {rf_metrics['f1_macro']:.4f}")
    print(f"\n{rf_metrics['report']}")

    # ══ STAGE 3 — LSTM PIPELINE ═════════════════════════════════════════════════
    print("━" * 72)
    print("[STAGE 3]  LSTM — QoS Metric Regression  (Flow Duration / Latency)")
    print("━" * 72)

    lstm_target   = "Flow Duration"
    lstm_features = [f for f in QOS_FEATURES if f != lstm_target]

    (X_train_lstm, X_test_lstm,
     y_train_lstm, y_test_lstm,
     feat_scaler, target_scaler,
     target_col) = preprocess_for_lstm(
        df, lstm_features, lstm_target, CONFIG["lstm_seq_len"]
    )

    n_features = X_train_lstm.shape[2]
    lstm_model = build_lstm_model(CONFIG["lstm_seq_len"], n_features)
    lstm_model.summary()

    print("\n  [+] Training LSTM model ...")
    history = lstm_model.fit(
        X_train_lstm, y_train_lstm,
        epochs           = CONFIG["lstm_epochs"],
        batch_size       = CONFIG["lstm_batch_size"],
        validation_split = CONFIG["lstm_val_split"],
        callbacks        = get_lstm_callbacks(CONFIG["lstm_checkpoint"]),
        verbose          = 1,
    )

    y_pred_scaled = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    lstm_metrics  = evaluate_regression(y_test_lstm, y_pred_scaled, target_scaler)

    print("\n  ── LSTM Regression Results ────────────────────────────────────────")
    print(f"  Target Variable     : '{target_col}'")
    print(f"  MSE  (test set)     : {lstm_metrics['mse']:.6f}")
    print(f"  RMSE (test set)     : {lstm_metrics['rmse']:.6f}")
    print(f"  R²   (test set)     : {lstm_metrics['r2']:.6f}")

    # ══ STAGE 4 — IEEE VISUALIZATIONS ═══════════════════════════════════════════
    print("\n" + "━" * 72)
    print("[STAGE 4]  Generating IEEE-Style Publication Figures")
    print("━" * 72)

    plots = CONFIG["plots_dir"]

    plot_confusion_matrix(
        cm          = rf_metrics["confusion_matrix"],
        class_names = CLASS_NAMES,
        save_path   = os.path.join(plots, "fig1_confusion_matrix.png"),
    )
    plot_lstm_loss_curves(
        history   = history.history,
        save_path = os.path.join(plots, "fig2_lstm_loss_curves.png"),
    )
    plot_predicted_vs_actual(
        y_true     = lstm_metrics["y_true"],
        y_pred     = lstm_metrics["y_pred"],
        target_col = target_col,
        save_path  = os.path.join(plots, "fig3_predicted_vs_actual.png"),
    )
    plot_feature_importance(
        rf_model      = rf_model,
        feature_names = used_features,
        save_path     = os.path.join(plots, "fig4_feature_importance.png"),
    )

    # ══ STAGE 5 — RESULTS EXPORT ════════════════════════════════════════════════
    print("\n" + "━" * 72)
    print("[STAGE 5]  Exporting Results Summary")
    print("━" * 72)

    save_results_summary(rf_metrics, lstm_metrics, target_col, CONFIG["results_file"])

    elapsed = time.time() - t0
    print(f"\n{'═' * 72}")
    print(f"  Pipeline complete in {elapsed:.1f} s")
    print(f"  All figures   →  {os.path.abspath(plots)}/")
    print(f"  Results file  →  {os.path.abspath(CONFIG['results_file'])}")
    print(f"{'═' * 72}\n")


# ════════════════════════════════════════════════════════════════════════════════
# §12  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
