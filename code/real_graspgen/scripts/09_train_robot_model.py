"""Step 9 - make the ML predict what the robot arm will actually do.

Compares, on robot-labelled tabletop data (step 8):
  M0  floating model as is (trained on GraspGen-style shake-test labels)
  M1  floating model + isotonic tabletop calibration (the app's 'Test all' correction)
  M2  XGBoost trained on robot labels, 38 original features
  M3  M2 + 6 table-aware features
  M4  M3 + floating-model probability as an input (stacking: keeps what the big dataset taught)
E7  5-fold CV grouped by object on the 300 library objects (both placements of an object stay together)
E8  final: train on all library objects -> test on the 150 never-seen objects (bootstrap CIs, McNemar)
E9  learning curve: how many robot-labelled objects are needed
Saves results/robot_model.joblib (M4) for the app.
"""
import json, os, sys, warnings
import joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from graspml.features import ALL
from graspml.metrics import ece

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
from graspml.tabletop import TABLE
FEATS = {"M2": ALL, "M3": ALL + TABLE, "M4": ALL + TABLE + ["p_float"]}
NAMES = {"M0": "Floating model (no adaptation)", "M1": "Floating + tabletop calibration",
         "M2": "Robot-trained, 38 features", "M3": "Robot-trained, + table features",
         "M4": "Robot-trained, + table + stacking"}
SEED = 42


def xgb(depth=5):
    return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=depth, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, reg_lambda=1.0, tree_method="hist", n_jobs=2, random_state=SEED,
                         eval_metric="logloss")


def predict_all(tr, te, depth=5):
    """Scores of every method on `te`, fitted on `tr` only."""
    out = {"M0": te.p_float.values,
           "M1": IsotonicRegression(out_of_bounds="clip").fit(tr.p_float, tr.robot_success).predict(te.p_float)}
    for m, f in FEATS.items():
        out[m] = xgb(depth).fit(tr[f].values, tr.robot_success.values).predict_proba(te[f].values)[:, 1]
    return out


def metrics(d, p):
    y = d.robot_success.values
    g = d.object_id.astype(str) + "#" + d.placement.astype(str)
    top = pd.DataFrame({"g": g.values, "p": p, "y": y}).sort_values("p", ascending=False).groupby("g").head(1)
    gp = pd.DataFrame({"g": g.values, "p": p, "y": y}).groupby("g").agg(p=("p", "max"))
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), f1=f1_score(y, p >= 0.5),
                brier=brier_score_loss(y, p), ece=ece(y, p), mean_pred=float(p.mean()), actual=float(y.mean()),
                pick_success=float(top.y.mean()), pick_pred=float(top.p.mean()),
                pick_gap=float(abs(top.p.mean() - top.y.mean())))


def top1(d, p):
    g = d.object_id.astype(str) + "#" + d.placement.astype(str)
    t = pd.DataFrame({"g": g.values, "p": p, "y": d.robot_success.values}).sort_values("p", ascending=False).groupby("g").head(1)
    return t.sort_values("g").y.values


if __name__ == "__main__":
    lib = pd.read_csv(os.path.join(ROOT, "data", os.environ.get("TT_TRAIN", "tabletop_library.csv")))
    uns = pd.read_csv(os.path.join(ROOT, "data", os.environ.get("TT_TEST", "tabletop_unseen.csv")))
    print(f"library {len(lib)} grasps / {lib.object_id.nunique()} objects, success {lib.robot_success.mean():.3f}; "
          f"unseen {len(uns)} / {uns.object_id.nunique()}, success {uns.robot_success.mean():.3f}")

    # depth chosen by grouped CV log-loss on library only (M4)
    gkf = GroupKFold(n_splits=5)
    best_depth, best_ll = None, 9
    for depth in (3, 5, 7):
        ll = []
        for tr, te in gkf.split(lib, groups=lib.object_id):
            f = FEATS["M4"]
            p = xgb(depth).fit(lib.iloc[tr][f].values, lib.iloc[tr].robot_success.values).predict_proba(lib.iloc[te][f].values)[:, 1]
            ll.append(log_loss(lib.iloc[te].robot_success.values, p, labels=[0, 1]))
        if np.mean(ll) < best_ll:
            best_depth, best_ll = depth, float(np.mean(ll))
    print("depth", best_depth)

    # ---------------- E7: grouped CV on library objects
    rows = []
    for k, (tr, te) in enumerate(gkf.split(lib, groups=lib.object_id)):
        P = predict_all(lib.iloc[tr], lib.iloc[te], best_depth)
        for m, p in P.items():
            rows.append({"method": m, "fold": k, **metrics(lib.iloc[te], p)})
    cv = pd.DataFrame(rows).groupby("method").agg(["mean", "std"])
    cv.to_csv(os.path.join(RES, "E7_tabletop_cv.csv"))
    print(cv.xs("mean", axis=1, level=1)[["roc_auc", "f1", "brier", "ece", "mean_pred", "actual", "pick_success"]].round(3).to_string())

    # ---------------- E8: final test on never-seen objects
    P = predict_all(lib, uns, best_depth)
    rng = np.random.default_rng(0)
    fin = {}
    t1 = {m: top1(uns, p) for m, p in P.items()}
    for m, p in P.items():
        r = metrics(uns, p)
        b = rng.choice(t1[m], (5000, len(t1[m]))).mean(1)
        r["pick_ci"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        if m != "M4":
            a_, b_ = t1["M4"], t1[m]
            n01, n10 = int(((a_ == 1) & (b_ == 0)).sum()), int(((a_ == 0) & (b_ == 1)).sum())
            r["mcnemar_p_vs_M4"] = float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            r["M4_wins"], r["other_wins"] = n01, n10
        fin[m] = r
    oracle = float(uns.groupby(["object_id", "placement"]).robot_success.max().mean())
    json.dump({"depth": best_depth, "oracle_pick": oracle, "n_unseen_grasps": len(uns), "n_library_grasps": len(lib),
               "methods": fin}, open(os.path.join(RES, "E8_tabletop_unseen.json"), "w"), indent=1, default=float)
    print(pd.DataFrame(fin).T[["roc_auc", "f1", "brier", "ece", "mean_pred", "actual", "pick_success", "pick_pred"]].round(3).to_string())
    print("oracle pick", round(oracle, 3))

    # ---------------- E9: learning curve (robot-labelled training objects)
    objs = np.array(sorted(lib.object_id.unique()))
    lc = []
    for n in (10, 25, 50, 100, 200, len(objs)):
        for s in range(3 if n < len(objs) else 1):
            sel = np.random.default_rng(s).choice(objs, n, replace=False)
            Pn = predict_all(lib[lib.object_id.isin(sel)], uns, best_depth)
            for m in ("M1", "M4"):
                lc.append({"n_objects": n, "method": m, **{k: v for k, v in metrics(uns, Pn[m]).items() if k in ("roc_auc", "ece", "pick_success")}})
    lc = pd.DataFrame(lc).groupby(["n_objects", "method"]).mean().reset_index()
    lc.to_csv(os.path.join(RES, "E9_tabletop_learning_curve.csv"), index=False)
    print(lc.round(3).to_string(index=False))

    # ---------------- final model for the app + importance
    final = xgb(best_depth).fit(lib[FEATS["M4"]].values, lib.robot_success.values)
    imp = pd.Series(final.feature_importances_, index=FEATS["M4"]).sort_values(ascending=False)
    imp.to_csv(os.path.join(RES, "E8_robot_model_importance.csv"))
    joblib.dump({"model": final, "features": FEATS["M4"], "table_features": TABLE, "threshold": 0.5,
                 "depth": best_depth, "trained_on": f"robot-labelled tabletop executions, {lib.object_id.nunique()} objects"},
                os.path.join(RES, "robot_model.joblib"))

    # ---------------- figures
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    cols = {"M0": "#9aa5b1", "M1": "#e07a2a", "M4": "#2a6fdb"}
    y = uns.robot_success.values
    for m in ("M0", "M1", "M4"):
        p = P[m]; bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 15]
        ax[0].plot(xs, ys, "o-", ms=4, color=cols[m], label=f"{NAMES[m]} (ECE {fin[m]['ece']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("predicted P(success)"); ax[0].set_ylabel("robot success rate")
    ax[0].set_title(f"Prediction vs robot, {uns.object_id.nunique()} unseen objects"); ax[0].legend(fontsize=7, frameon=False)
    ms = list(NAMES); xx = np.arange(len(ms))
    ax[1].bar(xx, [fin[m]["pick_success"] for m in ms], color=["#9aa5b1", "#e07a2a", "#c9d7f2", "#8fb0f5", "#2a6fdb"],
              yerr=[[fin[m]["pick_success"] - fin[m]["pick_ci"][0] for m in ms], [fin[m]["pick_ci"][1] - fin[m]["pick_success"] for m in ms]], capsize=3)
    ax[1].axhline(oracle, color="k", ls=":", lw=.8); ax[1].text(len(ms) - .5, oracle + .01, "oracle", ha="right", fontsize=7)
    ax[1].set_xticks(xx, ["M0", "M1", "M2", "M3", "M4"]); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("pick success (best grasp, 1 attempt)")
    ax[1].set_title("Grasp selection on unseen objects")
    for m, mk in (("M1", "s--"), ("M4", "o-")):
        d = lc[lc.method == m]; ax[2].plot(d.n_objects, d.roc_auc, mk, color=cols[m], label=f"{NAMES[m]}")
    ax[2].set_xscale("log"); ax[2].set_xlabel("robot-labelled training objects"); ax[2].set_ylabel("ROC-AUC on unseen objects")
    ax[2].set_title("How much robot data is needed"); ax[2].legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_robot_trained_model.png")); plt.close()
    print("saved")
