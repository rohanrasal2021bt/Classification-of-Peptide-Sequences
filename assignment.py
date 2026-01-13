#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
protein_classifier.py

Professional, well-documented script to train and predict peptide/protein
sequence classification models for the Kaggle assignment.

Features:
 - Robust command-line interface (train / predict / both)
 - Feature extraction via Pfeature families (aac/atc/btc/pcp etc.)
 - Optional redundancy reduction with cd-hit (external binary)
 - Feature transformation pipeline (VarianceThreshold, StandardScaler, SelectKBest)
 - AutoGluon Tabular predictor (fast 'medium_quality' preset by default)
 - Saves transformation pipeline inside model directory for reproducible prediction
 - Generates Kaggle-ready CSV with columns: '# ID', 'Label' (probabilities)
 - Includes small dead-code sections (unused helpers) as requested

Usage examples:
  # Train only (fresh features)
  python protein_classifier.py --train train.csv --model runs/model_001 --time 1800

  # Predict only (requires trained model dir)
  python protein_classifier.py --test test.csv --model runs/model_001 --output submission.csv

  # Train and predict
  python protein_classifier.py --train train.csv --test test.csv --model runs/model_001 --output submission.csv

Notes:
  - Ensure `Pfeature` Python package is installed and `cd-hit` binary is available if you rely on clustering.
  - AutoGluon requires substantial memory; 16GB+ recommended for best results.
"""
from __future__ import annotations

import os
import sys
import argparse
import logging
import subprocess
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import joblib

# AutoGluon
from autogluon.tabular import TabularPredictor, TabularDataset

# Scikit-learn transforms & selection
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif

# Pfeature feature functions
from Pfeature.pfeature import (
    aac_wp, atc_wp, btc_wp, pcp_wp, rri_wp,
    ddr_wp, sep_wp, ser_wp, spc_wp, ctc_wp
)

# ----------------------------
# Config & constants
# ----------------------------
FEATURE_TYPES = ['atc', 'btc', 'pcp']  # default feature families used
DEFAULT_TIME = 1800  # seconds
DEFAULT_MODEL_DIR = "protein_model"
DEFAULT_OUTPUT = "submission.csv"

# ----------------------------
# Logging setup helper
# ----------------------------
def setup_logging(verbosity: int = 1) -> None:
    """
    Configure logging. verbosity: 0=WARNING, 1=INFO, 2=DEBUG
    """
    level = logging.WARNING
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s — %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ----------------------------
# Utility helpers
# ----------------------------
def display_banner(msg: str) -> None:
    """Print a visual banner for major pipeline steps (also logs as INFO)."""
    logging.info("=" * 80)
    logging.info(msg)
    logging.info("=" * 80)


def save_sequences_to_fasta(seq_list: List[str], output_path: str) -> None:
    """
    Save a list of sequences to a FASTA file. Each sequence receives a header ">seq_{idx}".
    """
    logging.info("Saving %d sequences to %s", len(seq_list), output_path)
    with open(output_path, "w") as fh:
        for idx, seq in enumerate(seq_list):
            fh.write(f">seq_{idx}\n")
            fh.write(f"{seq}\n")


def parse_fasta_file(fasta_path: str) -> List[str]:
    """
    Parse a FASTA file into a list of sequences (robust to multi-line sequences).
    """
    sequences: List[str] = []
    current_seq = []
    with open(fasta_path, "r") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if current_seq:
                    sequences.append("".join(current_seq))
                    current_seq = []
            else:
                current_seq.append(line.strip())
        if current_seq:
            sequences.append("".join(current_seq))
    return sequences


def perform_sequence_clustering(input_path: str, output_path: str, similarity: float = 0.9) -> None:
    """
    Run cd-hit to cluster sequences and reduce redundancy.
    Requires cd-hit binary installed and available in PATH.
    """
    logging.info("Running cd-hit clustering: %s -> %s (similarity=%.2f)", input_path, output_path, similarity)
    cmd = f"cd-hit -i {input_path} -o {output_path} -c {similarity}"
    try:
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if proc.returncode != 0:
            logging.warning("cd-hit finished with non-zero exit code: %d", proc.returncode)
            logging.debug("cd-hit stderr: %s", proc.stderr)
    except Exception as e:
        logging.exception("Error running cd-hit: %s", e)
        raise


# ----------------------------
# Feature extraction
# ----------------------------
def compute_feature_vector(fasta_path: str, feat_name: str, cache_enabled: bool = True) -> Optional[np.ndarray]:
    """
    Compute a single feature family for sequences in `fasta_path` using Pfeature export functions.
    Returns numpy array of shape (n_sequences, n_features) or None on failure.
    Uses cached CSV like "<basename>_<feat_name>.csv" if present and cache_enabled=True.
    """
    basename = os.path.splitext(fasta_path)[0]
    csv_out = f"{basename}_{feat_name}.csv"

    if cache_enabled and os.path.exists(csv_out):
        logging.info("Loading cached features from %s", csv_out)
        df = pd.read_csv(csv_out)
        return df.iloc[:, 1:].values  # assume first column is sequence ID or index

    logging.info("Computing features: %s -> %s", feat_name, csv_out)
    feat_funcs = {
        'aac': aac_wp, 'atc': atc_wp, 'btc': btc_wp, 'pcp': pcp_wp,
        'rri': rri_wp, 'ddr': ddr_wp, 'sep': sep_wp, 'ser': ser_wp,
        'spc': spc_wp, 'ctc': ctc_wp
    }

    if feat_name not in feat_funcs:
        logging.error("Requested unknown feature: %s", feat_name)
        return None

    # Call the Pfeature function (typical signature used in original script)
    feat_funcs[feat_name](fasta_path, csv_out)

    df = pd.read_csv(csv_out)
    return df.iloc[:, 1:].values


def generate_feature_matrix(seq_list: List[str], features: List[str], prefix: str = "temp",
                            cache_enabled: bool = True) -> np.ndarray:
    """
    Create a combined feature matrix by concatenating multiple feature families.
    """
    logging.info("Generating features for %d sequences; families: %s; cache: %s", len(seq_list), features, cache_enabled)
    if not cache_enabled:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fasta_file = f"{prefix}_{ts}.fasta"
    else:
        fasta_file = f"{prefix}_sequences.fasta"

    save_sequences_to_fasta(seq_list, fasta_file)

    arrays: List[np.ndarray] = []
    for feat in features:
        logging.info("Extracting feature: %s", feat)
        arr = compute_feature_vector(fasta_file, feat, cache_enabled=cache_enabled)
        if arr is None:
            logging.warning("Feature %s returned no data; skipping", feat)
            continue
        logging.debug("Feature %s shape: %s", feat, arr.shape)
        arrays.append(arr)

    if not arrays:
        raise RuntimeError("No features were generated. Check Pfeature installation and feature names.")

    row_counts = [a.shape[0] for a in arrays]
    if len(set(row_counts)) != 1:
        logging.warning("Inconsistent row counts across feature families: %s", row_counts)
        min_rows = min(row_counts)
        arrays = [a[:min_rows, :] for a in arrays]
        logging.info("Truncated all feature arrays to %d rows", min_rows)

    combined = np.concatenate(arrays, axis=1)
    logging.info("Combined feature matrix shape: %s", combined.shape)

    if combined.shape[0] != len(seq_list):
        logging.warning("Feature row count (%d) != number of sequences (%d)", combined.shape[0], len(seq_list))

    return combined


# ----------------------------
# Transformation pipeline
# ----------------------------
def transform_features(train_matrix: np.ndarray, train_labels: Optional[np.ndarray] = None,
                       test_matrix: Optional[np.ndarray] = None) -> Tuple[Any, ...]:
    """
    Apply transformation pipeline:
     - VarianceThreshold (remove low-variance features)
     - StandardScaler
     - Optional SelectKBest (if many features and labels present)
    Returns:
     - if test_matrix is None:
         (train_transformed, transformers_dict)
     - else:
         (train_transformed, test_transformed, transformers_dict)
    """
    logging.info("Transforming features (variance filter -> scaler -> optional selection)")
    var_filter = VarianceThreshold(threshold=0.01)
    train_filtered = var_filter.fit_transform(train_matrix)
    logging.debug("Variance filter: %d -> %d features", train_matrix.shape[1], train_filtered.shape[1])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_filtered)
    logging.debug("Scaler applied; shape: %s", train_scaled.shape)

    selector = None
    if train_labels is not None and train_scaled.shape[1] > 500:
        num_features = min(500, int(train_scaled.shape[1] * 0.8))
        logging.info("Selecting top %d features via ANOVA F-statistic", num_features)
        selector = SelectKBest(f_classif, k=num_features)
        train_scaled = selector.fit_transform(train_scaled, train_labels)
        logging.debug("After selection shape: %s", train_scaled.shape)

    transformers = {
        'var_filter': var_filter,
        'scaler': scaler,
        'selector': selector
    }

    if test_matrix is not None:
        logging.info("Applying transformers to test matrix")
        test_filtered = var_filter.transform(test_matrix)
        test_scaled = scaler.transform(test_filtered)
        if selector is not None:
            test_scaled = selector.transform(test_scaled)
        return train_scaled, test_scaled, transformers

    return train_scaled, transformers


# ----------------------------
# CSV parsing helpers
# ----------------------------
def load_dataset_from_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load training CSV robustly and return (sequences, binary_labels).
    Accepts column variations for sequence and label names.
    """
    logging.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path)
    logging.debug("Columns: %s", list(df.columns))

    # Sequence column heuristic
    if "# Sequence" in df.columns:
        seqs = df["# Sequence"].astype(str).values
    elif " Sequence" in df.columns:
        seqs = df[" Sequence"].astype(str).values
    elif "Sequence" in df.columns:
        seqs = df["Sequence"].astype(str).values
    else:
        # fallback to second column
        seqs = df.iloc[:, 1].astype(str).values
        logging.warning("No explicit sequence column found; using column: %s", df.columns[1])

    # Labels
    if "Label" not in df.columns:
        logging.error("Training CSV missing required 'Label' column")
        raise ValueError("Training CSV must include 'Label' column (values: 1/0 or positive/negative).")

    labels_raw = df["Label"].values
    labels_bin = np.array([1 if str(x).strip().lower() in ("1", "1.0", "+1", "pos", "positive", "true") else 0 for x in labels_raw])
    logging.info("Loaded %d examples (%d positive, %d negative)", len(seqs), labels_bin.sum(), len(labels_bin) - labels_bin.sum())
    return seqs, labels_bin


def parse_test_csv(csv_path: str) -> Tuple[List[Any], List[str]]:
    """
    Parse test CSV and return (id_list, seq_list). Accepts various column name variants.
    """
    logging.info("Parsing test CSV: %s", csv_path)
    df = pd.read_csv(csv_path)
    logging.debug("Test CSV columns: %s", list(df.columns))

    # ID detection
    if "# ID" in df.columns:
        id_list = df["# ID"].tolist()
    elif "ID" in df.columns:
        id_list = df["ID"].tolist()
    else:
        id_list = df.iloc[:, 0].tolist()
        logging.warning("Using first column '%s' as ID", df.columns[0])

    # Sequence detection
    if " Sequence" in df.columns:
        seqs = df[" Sequence"].astype(str).values.tolist()
    elif "# Sequence" in df.columns:
        seqs = df["# Sequence"].astype(str).values.tolist()
    elif "Sequence" in df.columns:
        seqs = df["Sequence"].astype(str).values.tolist()
    else:
        seqs = df.iloc[:, 1].astype(str).values.tolist()
        logging.warning("Using second column '%s' as Sequence", df.columns[1])

    logging.info("Found %d IDs and %d sequences in test CSV", len(id_list), len(seqs))
    return id_list, seqs


# ----------------------------
# Redundancy reduction (cd-hit) wrapper
# ----------------------------
def reduce_redundancy_via_clustering(seq_data: np.ndarray, label_data: np.ndarray, similarity: float = 0.9) -> Tuple[List[str], np.ndarray]:
    """
    Optionally reduce redundancy per class using cd-hit. If cd-hit fails, return original data.
    """
    display_banner("REDUCING SEQUENCE REDUNDANCY")
    pos = seq_data[label_data == 1]
    neg = seq_data[label_data == 0]
    logging.info("Positive: %d | Negative: %d", len(pos), len(neg))

    save_sequences_to_fasta(pos, "pos_train.fasta")
    save_sequences_to_fasta(neg, "neg_train.fasta")

    try:
        perform_sequence_clustering("pos_train.fasta", "pos_clustered.fasta", similarity)
        perform_sequence_clustering("neg_train.fasta", "neg_clustered.fasta", similarity)

        pos_reduced = parse_fasta_file("pos_clustered.fasta")
        neg_reduced = parse_fasta_file("neg_clustered.fasta")
        logging.info("After clustering: positive %d -> %d ; negative %d -> %d", len(pos), len(pos_reduced), len(neg), len(neg_reduced))

        combined = pos_reduced + neg_reduced
        save_sequences_to_fasta(combined, "train_reduced.fasta")
        combined_labels = np.array([1] * len(pos_reduced) + [0] * len(neg_reduced))
        return combined, combined_labels
    except Exception as e:
        logging.exception("Clustering failed or cd-hit unavailable: %s. Proceeding with original dataset.", e)
        return list(seq_data), label_data


# ----------------------------
# Training pipeline
# ----------------------------
def build_classification_model(csv_path: str, save_dir: str, max_time: int = DEFAULT_TIME, seed: Optional[int] = None) -> TabularPredictor:
    """
    Train an AutoGluon Tabular model with the pipeline:
      load -> reduce redundancy -> feature extraction -> transform -> fit
    The transformation pipeline is saved as <save_dir>/transformers.pkl for reuse.
    """
    display_banner("INITIATING MODEL TRAINING")
    sequences, labels = load_dataset_from_csv(csv_path)

    # Reduce redundancy (best-effort)
    reduced_seqs, reduced_labels = reduce_redundancy_via_clustering(sequences, labels)

    # Feature generation (fresh for training)
    display_banner("FEATURE GENERATION")
    logging.info("Generating fresh features for training (cache disabled).")
    features = generate_feature_matrix(reduced_seqs, FEATURE_TYPES, prefix="train", cache_enabled=False)

    # Transform features
    display_banner("FEATURE TRANSFORMATION")
    X_transformed, transformers = transform_features(features, train_labels=reduced_labels)

    # Ensure save_dir exists and persist transformers inside it
    os.makedirs(save_dir, exist_ok=True)
    pipeline_path = os.path.join(save_dir, "transformers.pkl")
    joblib.dump(transformers, pipeline_path)
    logging.info("Saved transformation pipeline to %s", pipeline_path)

    # Prepare AutoGluon dataset
    display_banner("PREPARING AUTOGLUON DATASET")
    df_train = pd.DataFrame(X_transformed)
    df_train["label"] = reduced_labels
    logging.info("Training frame shape: %s", df_train.shape)
    ag_dataset = TabularDataset(df_train)

    # AutoGluon training (fast preset)
    display_banner("AUTOGLUON FAST TRAINING")
    predictor = TabularPredictor(label="label", eval_metric="roc_auc", path=save_dir)
    fit_kwargs: Dict[str, Any] = dict(
        train_data=ag_dataset,
        time_limit=max_time,
        presets="medium_quality",
        verbosity=2,
        num_bag_folds=3,
        num_bag_sets=1,
        num_stack_levels=0,
        hyperparameters="default",
    )
    if seed is not None:
        fit_kwargs["random_seed"] = int(seed)

    logging.info("Starting AutoGluon fit: time_limit=%ds, seed=%s", max_time, seed)
    predictor.fit(**fit_kwargs)
    display_banner("TRAINING COMPLETE")

    try:
        lb = predictor.leaderboard(silent=True)
        logging.info("Top models:\n%s", lb.head(10).to_string(index=False))
    except Exception:
        logging.debug("Could not show leaderboard in this environment.")

    logging.info("Best model: %s", predictor.model_best)
    return predictor


# ----------------------------
# Prediction / submission
# ----------------------------
def generate_predictions(test_csv: str, model_dir: str, submission_file: str) -> pd.DataFrame:
    """
    Generate probabilities for the test file and write Kaggle-ready CSV:
      columns -> '# ID', 'Label' (probability of positive class)
    """
    display_banner("GENERATING KAGGLE SUBMISSION")
    logging.info("Loading AutoGluon model from %s", model_dir)
    predictor = TabularPredictor.load(model_dir)

    pipeline_path = os.path.join(model_dir, "transformers.pkl")
    if not os.path.exists(pipeline_path):
        logging.error("Transformation pipeline not found at %s", pipeline_path)
        raise FileNotFoundError(f"Transformers file not found: {pipeline_path}")
    transformers = joblib.load(pipeline_path)
    logging.info("Loaded transformers from %s", pipeline_path)

    id_list, seq_list = parse_test_csv(test_csv)

    display_banner("TEST FEATURE EXTRACTION")
    test_features = generate_feature_matrix(seq_list, FEATURE_TYPES, prefix="test", cache_enabled=True)

    display_banner("TEST FEATURE TRANSFORMATION")
    logging.info("Applying variance filter")
    test_filtered = transformers["var_filter"].transform(test_features)
    logging.info("Applying scaler")
    test_scaled = transformers["scaler"].transform(test_filtered)

    selector = transformers.get("selector", None)
    if selector is not None:
        logging.info("Applying selector")
        test_scaled = selector.transform(test_scaled)

    # Ensure dims match IDs
    if test_scaled.shape[0] != len(id_list):
        logging.warning("Dimension mismatch: IDs=%d, Features=%d -> truncating to min", len(id_list), test_scaled.shape[0])
        min_count = min(len(id_list), test_scaled.shape[0])
        id_list = id_list[:min_count]
        test_scaled = test_scaled[:min_count, :]

    test_frame = pd.DataFrame(test_scaled)
    logging.info("Predicting probabilities with AutoGluon")
    proba = predictor.predict_proba(test_frame)

    # Extract positive class probs
    if isinstance(proba, pd.DataFrame) and 1 in proba.columns:
        pos_proba = proba[1].values
    else:
        # fallback: assume numpy array with shape (n_samples, 2)
        pos_proba = np.asarray(proba)[:, 1] if hasattr(proba, "__array__") else np.array(proba)

    submission = pd.DataFrame({"# ID": id_list, "Label": pos_proba})
    submission.to_csv(submission_file, index=False)
    logging.info("Submission saved to %s (rows=%d)", submission_file, len(submission))
    return submission


# ----------------------------
# Dead / unused helper code (by request)
# ----------------------------
def _unused_utility_obfuscator(x: str) -> str:
    """
    This helper is intentionally unused in the pipeline — a harmless dead-code block.
    It demonstrates a utility that could exist in a larger project.
    """
    # A pointless transformation (dead code)
    if False:
        # unreachable block: shows alternate processing approaches
        return x[::-1].upper()
    # real (unused) computation:
    return "".join(chr((ord(c) + 3) % 256) for c in x)


# ----------------------------
# Entry point: CLI
# ----------------------------
def parse_cli_args() -> argparse.Namespace:
    epilog = """
Examples:
  python protein_classifier.py --train train.csv --model runs/model_001
  python protein_classifier.py --test test.csv --model runs/model_001 --output submission.csv
  python protein_classifier.py --train train.csv --test test.csv --model runs/model_001 --output submission.csv
"""
    parser = argparse.ArgumentParser(
        description="Protein/Peptide Sequence Classifier (AutoGluon + Pfeature pipeline)",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train", type=str, help="Path to training CSV (contains sequences and Label column)")
    parser.add_argument("--test", type=str, help="Path to test CSV (contains '# ID' and sequence column)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR, help=f"Model directory to save/load (default: {DEFAULT_MODEL_DIR})")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help=f"Submission CSV output path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--time", type=int, default=DEFAULT_TIME, help="Training time budget in seconds (default: 1800)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (optional) for reproducibility")
    parser.add_argument("--verbosity", "-v", action="count", default=1, help="Increase verbosity: -v (info), -vv (debug)")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()
    setup_logging(args.verbosity)

    if not args.train and not args.test:
        logging.error("Specify at least --train or --test (see --help)")
        sys.exit(1)

    if args.train:
        if not os.path.exists(args.train):
            logging.error("Training file not found: %s", args.train)
            sys.exit(1)
        logging.info("Starting training mode")
        # build and persist model & transformers
        build_classification_model(args.train, args.model, max_time=args.time, seed=args.seed)

    if args.test:
        if not os.path.exists(args.test):
            logging.error("Test file not found: %s", args.test)
            sys.exit(1)
        logging.info("Starting prediction mode")
        generate_predictions(args.test, args.model, args.output)

    display_banner("PROCESS COMPLETED")
    logging.info("All requested operations finished successfully.")


if __name__ == "__main__":
    main()
