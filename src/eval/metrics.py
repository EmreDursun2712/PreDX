"""Multiclass + binary evaluation utilities."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    balanced_accuracy_score, f1_score, confusion_matrix,
    classification_report, roc_curve,
)
from sklearn.calibration import calibration_curve


def predict_proba_aligned(pipe, X, classes):
    """Return probabilities in a fixed class order regardless of model.classes_."""
    proba = pipe.predict_proba(X)
    order = list(pipe.classes_)
    out = np.zeros((len(X), len(classes)))
    for i, c in enumerate(classes):
        out[:, i] = proba[:, order.index(c)]
    return out


def score_multiclass(y_true, proba, classes):
    yb = label_binarize(y_true, classes=classes)
    y_pred = np.array(classes)[proba.argmax(axis=1)]
    res = {
        "AUROC_macro_ovr": roc_auc_score(yb, proba, average="macro", multi_class="ovr"),
        "AUPRC_macro":     average_precision_score(yb, proba, average="macro"),
        "Balanced_Acc":    balanced_accuracy_score(y_true, y_pred),
        "Macro_F1":        f1_score(y_true, y_pred, average="macro"),
        "Weighted_F1":     f1_score(y_true, y_pred, average="weighted"),
    }
    for i, c in enumerate(classes):
        res[f"Brier[{c}]"] = brier_score_loss(yb[:, i], proba[:, i])
    return res


def score_binary(y_true, proba_pos):
    y_pred = (proba_pos >= 0.5).astype(int)
    return {
        "AUROC":         roc_auc_score(y_true, proba_pos),
        "AUPRC":         average_precision_score(y_true, proba_pos),
        "Balanced_Acc":  balanced_accuracy_score(y_true, y_pred),
        "Macro_F1":      f1_score(y_true, y_pred, average="macro"),
        "Weighted_F1":   f1_score(y_true, y_pred, average="weighted"),
        "Brier":         brier_score_loss(y_true, proba_pos),
    }


def plot_confusion(y_true, y_pred, classes, title, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)
    fig.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()


def plot_roc_multi(y_true, proba, classes, title, out_path: Path):
    yb = label_binarize(y_true, classes=classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(yb[:, i], proba[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC={roc_auc_score(yb[:, i], proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(out_path, dpi=120); plt.close()


def plot_roc_binary(y_true, proba_pos, title, out_path: Path):
    fpr, tpr, _ = roc_curve(y_true, proba_pos)
    auc = roc_auc_score(y_true, proba_pos)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUROC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend(); plt.tight_layout()
    plt.savefig(out_path, dpi=120); plt.close()


def plot_calibration(y_true, proba_pos, title, out_path: Path):
    frac, mean_pred = calibration_curve(y_true, proba_pos, n_bins=10)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(mean_pred, frac, "o-", label="model")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title(title); ax.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
