"""Classification, calibration and *ranking* metrics.

The robot does not care about accuracy over all grasps - it executes ONE grasp per
object. So besides Accuracy/Precision/Recall/F1/ROC-AUC we report:
  * top1_success : success rate of the highest-scored candidate per object
  * prec_at_5    : mean success rate of the 5 highest-scored candidates per object
  * ECE / Brier  : is P(success) a trustworthy probability? (needed for thresholds)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def ranking(y, p, groups, k=5):
    df = pd.DataFrame({"y": y, "p": p, "g": groups})
    top1, pk, oracle = [], [], []
    for _, d in df.groupby("g"):
        d = d.sort_values("p", ascending=False)
        top1.append(d.y.iloc[0]); pk.append(d.y.iloc[:k].mean()); oracle.append(d.y.max())
    return float(np.mean(top1)), float(np.mean(pk)), float(np.mean(oracle))


def all_metrics(y, p, groups=None, thr=0.5):
    y = np.asarray(y); p = np.asarray(p)
    yhat = (p >= thr).astype(int)
    out = dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
               recall=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
               roc_auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
               pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p), ece=ece(y, p))
    if groups is not None:
        out["top1_success"], out["prec_at_5"], out["oracle_top1"] = ranking(y, p, groups)
    return out
