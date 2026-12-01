"""Step 6 - statistics for the robot validation + 'hard subset' check of the classifier.

Selection strategies (one grasp per object, outcome = real arm execution):
  S0 Random candidate (no checks)          S1 Random feasible candidate
  S2 Geometric heuristic within F          S3 ML argmax, NO feasibility filter (slide-4 counter-example)
  S4 ML argmax within F  (proposed)        S5 ML-robust argmax within F (enhancement)
  Oracle: any feasible candidate succeeds
95% CIs by bootstrap over objects; paired exact McNemar tests vs S4.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.metrics import all_metrics, ece

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
rng = np.random.default_rng(0)


def pick(d, score, feasible_only):
    c = d[d.feasible == 1] if feasible_only else d
    if len(c) == 0:
        return 0
    if score is None:
        return int(c.sample(1, random_state=int(rng.integers(1 << 31))).executed_success.iloc[0])
    return int(c.loc[c[score].idxmax(), "executed_success"])


def boot(x, n=5000):
    x = np.asarray(x); b = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def mcnemar(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0, n01, n10


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RES, "E6_robot_candidates.csv"))
    objs = [d for _, d in df.groupby("object_id")]
    strategies = {"S0 Random (no checks)": (None, False), "S1 Random feasible": (None, True),
                  "S2 Geometric heuristic + feasibility": ("heuristic", True), "S3 ML only (no feasibility)": ("p", False),
                  "S4 ML + feasibility (proposed)": ("p", True), "S5 ML-robust + feasibility": ("p_robust", True)}
    R = {}
    for name, (score, fo) in strategies.items():
        reps = 20 if score is None else 1                     # average random strategies over repeats
        R[name] = np.mean([[pick(d, score, fo) for d in objs] for _ in range(reps)], axis=0)
    R["Oracle (any feasible success)"] = np.array([int(d[d.feasible == 1].executed_success.max() if d.feasible.any() else 0) for d in objs])
    s3_infeasible = np.mean([int(d.loc[d.p.idxmax(), "feasible"] == 0) for d in objs])
    ref = R["S4 ML + feasibility (proposed)"]
    tab = []
    for k, v in R.items():
        lo, hi = boot(v)
        row = {"strategy": k, "success_rate": v.mean(), "ci95_lo": lo, "ci95_hi": hi}
        if k != "S4 ML + feasibility (proposed)" and set(np.unique(v)) <= {0, 1}:
            row["mcnemar_p_vs_S4"], row["S4_only_wins"], row["other_only_wins"] = mcnemar(ref, v)
        tab.append(row)
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(RES, "E6_strategy_comparison.csv"), index=False)
    print(tab.round(3).to_string(index=False)); print(f"S3 picks an infeasible grasp on {s3_infeasible:.0%} of objects")

    ex = df[df.feasible == 1]
    reasons = df.reason.value_counts(normalize=True).to_dict()
    pred_vs_real = {
        "n_new_objects": int(df.object_id.nunique()), "n_candidates": int(len(df)), "n_executed": int(len(ex)),
        "feasible_fraction": float(df.feasible.mean()), "rejection_reasons": reasons,
        "s3_picks_infeasible_fraction": float(s3_infeasible),
        "executed_auc_P": float(roc_auc_score(ex.executed_success, ex.p)),
        "executed_auc_P_robust": float(roc_auc_score(ex.executed_success, ex.p_robust)),
        "executed_auc_heuristic": float(roc_auc_score(ex.executed_success, ex.heuristic)),
        "executed_ece_P": float(ece(ex.executed_success.values, ex.p.values)),
        "executed_success_rate": float(ex.executed_success.mean()), "mean_P_on_executed": float(ex.p.mean()),
        "floating_vs_executed_agreement": float((ex.floating_label == ex.executed_success).mean()),
        "floating_label_auc_P": float(roc_auc_score(df.floating_label, df.p)),
        "floating_metrics_new_objects": all_metrics(df.floating_label.values, df.p.values, df.object_id.values),
        "executed_success_given_floating_success": float(ex[ex.floating_label == 1].executed_success.mean()),
        "executed_success_given_floating_fail": float(ex[ex.floating_label == 0].executed_success.mean()),
    }
    # domain recalibration: isotonic map fitted on executions of HALF the new objects, tested on the other half
    from sklearn.isotonic import IsotonicRegression
    o = np.array(sorted(ex.object_id.unique())); rng.shuffle(o)
    halves = [set(o[: len(o) // 2]), set(o[len(o) // 2:])]
    p_re = np.zeros(len(ex))
    for a_, b_ in ((0, 1), (1, 0)):
        fit = ex.object_id.isin(halves[a_]).values; tst = ex.object_id.isin(halves[b_]).values
        p_re[tst] = IsotonicRegression(out_of_bounds="clip").fit(ex.p.values[fit], ex.executed_success.values[fit]).predict(ex.p.values[tst])
    pred_vs_real["executed_ece_after_tabletop_recalibration"] = float(ece(ex.executed_success.values, p_re))
    pred_vs_real["executed_brier_before"] = float(np.mean((ex.p.values - ex.executed_success.values) ** 2))
    pred_vs_real["executed_brier_after"] = float(np.mean((p_re - ex.executed_success.values) ** 2))
    # hard subset: test grasps that are NOT trivially in collision
    te = pd.read_csv(os.path.join(RES, "E4_test_predictions.csv"))
    feats = pd.read_csv(os.path.join(ROOT, "data", "features.csv"), usecols=["object_id", "sim_collision"])
    te["sim_collision"] = feats[feats.object_id.isin(te.object_id.unique())].sim_collision.values
    h = te[te.sim_collision == 0]
    pred_vs_real["hard_subset_noncolliding_test"] = all_metrics(h.y.values, h.p_cal.values, h.object_id.values)
    pred_vs_real["per_kind_test_auc"] = {k: float(roc_auc_score(d.y, d.p_cal)) for k, d in te.groupby("kind") if d.y.nunique() > 1}
    json.dump(pred_vs_real, open(os.path.join(RES, "E6_prediction_vs_reality.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in pred_vs_real.items() if not isinstance(v, dict)}, indent=1, default=float))
    print("hard subset", {k: round(v, 3) for k, v in pred_vs_real["hard_subset_noncolliding_test"].items()})

    # figures
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    t = tab.iloc[::-1]
    cols = ["#9aa5b1" if not ("S4" in s or "S5" in s) else "#2a6fdb" for s in t.strategy]
    cols = ["#d9d9d9" if "Oracle" in s else c for s, c in zip(t.strategy, cols)]
    ax[0].barh(t.strategy, t.success_rate, xerr=[t.success_rate - t.ci95_lo, t.ci95_hi - t.success_rate], color=cols, capsize=3)
    for i, (v, hi) in enumerate(zip(t.success_rate, t.ci95_hi)): ax[0].text(hi + .02, i, f"{v:.0%}", va="center", fontsize=8)
    ax[0].set_xlim(0, 1.1); ax[0].set_xlabel("real pick success with the Panda arm (one attempt per new object)")
    ax[0].set_title(f"Grasp selection strategies on {df.object_id.nunique()} unseen objects (95% bootstrap CI)")
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(ex.p, bins) - 1, 0, 9)
    xs = [ex.p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
    ys = [ex.executed_success[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
    ys2 = [ex.floating_label[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
    ax[1].plot(xs, ys2, "s--", ms=3, color="#9aa5b1", label="floating-gripper label (training protocol)")
    ax[1].plot(xs, ys, "o-", ms=4, color="#2a6fdb", label="real arm execution on table")
    ax[1].plot([0, 1], [0, 1], "k:", lw=.8); ax[1].set_xlabel("predicted P(success)"); ax[1].set_ylabel("observed success rate")
    ax[1].set_title("Prediction vs reality (feasible, executed candidates)"); ax[1].legend(frameon=False, fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_robot_validation.png")); plt.close()
