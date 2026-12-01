"""Step 3 - model comparison under OBJECT-DISJOINT cross-validation, plus ablations.

Experiments
  E1  model comparison (5-fold StratifiedGroupKFold by object)
  E2  leakage check: the same models under a naive random (grasp-level) split
  E3  feature-group ablation for XGBoost (RAW vs +OBJ vs +GEOM vs +JAW vs invariant-only)
  E4  final model: train on 80% objects, isotonic calibration on held-out training objects,
      report on 20% never-seen test objects; saved for SHAP + robot validation.
"""
import json, os, sys, time, warnings
import joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from graspml.features import ALL, RAW, OBJ, GEOM, JAW, INVARIANT
from graspml.metrics import all_metrics

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
SEED = 42


def models(pos_weight=1.0):
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "RandomForest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, max_samples=0.3, n_jobs=2, random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-3, early_stopping=True,
                                                             max_iter=300, random_state=SEED)),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=SEED),
        "XGBoost": xgb(),
    }


def xgb(**kw):
    params = dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, reg_lambda=1.0, tree_method="hist", n_jobs=2, random_state=SEED,
                  eval_metric="logloss")
    params.update(kw)
    return XGBClassifier(**params)


def heuristic_score(df):
    """Non-learned geometric baseline an engineer might hand-write."""
    s = (df.jaw_frac > 0).astype(float) * df.jaw_antipodal
    s *= (df.width_exceeds_jaw == 0) * (df.palm_collision_pts == 0) * (df.finger_collision_pts == 0)
    return s.values + 1e-3 * df.approach_vs_normal.values


def cv_eval(df, feats, mk, splitter, groups=True):
    X, y, g = df[feats].values, df.object_in_gripper.values, df.object_id.values
    rows, oof = [], np.zeros(len(y))
    split = splitter.split(X, y, g) if groups else splitter.split(X, y)
    for k, (tr, te) in enumerate(split):
        m = mk()
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof[te] = p
        r = all_metrics(y[te], p, g[te]); r["fold"] = k
        rows.append(r)
    return pd.DataFrame(rows), oof


def summarize(name, res):
    s = res.drop(columns="fold").agg(["mean", "std"]).T
    return {f"{c}": f"{s.loc[c,'mean']:.3f} ± {s.loc[c,'std']:.3f}" for c in s.index}, s["mean"].to_dict()


if __name__ == "__main__":
    t0 = time.time()
    df = pd.read_csv(os.path.join(ROOT, "data", "features.csv"))
    y, g = df.object_in_gripper.values, df.object_id.values
    print(f"{len(df)} grasps | {df.object_id.nunique()} objects | success rate {y.mean():.3f}")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ---------------- E1 + E2
    table, means, oofs = {}, {}, {}
    for name, _ in models().items():
        mk = lambda name=name: models()[name]
        r_obj, oof = cv_eval(df, ALL, mk, sgkf)
        table[name], means[name] = summarize(name, r_obj)
        if name == "XGBoost":   # leakage check reported for the final model family only (dataset is large)
            r_rand, _ = cv_eval(df, ALL, mk, skf, groups=False)
            means[name]["random_split_roc_auc"] = r_rand.roc_auc.mean()
            means[name]["random_split_top1"] = r_rand.top1_success.mean()
        else:
            r_rand = r_obj.iloc[:0]
        oofs[name] = oof
        print(f"  {name:18s} object-split AUC {r_obj.roc_auc.mean():.3f}  random-split AUC {r_rand.roc_auc.mean() if len(r_rand) else float('nan'):.3f}  top1 {r_obj.top1_success.mean():.3f}  ({time.time()-t0:.0f}s)")
    # baselines without learning
    hs = heuristic_score(df)
    rows = []
    for k, (tr, te) in enumerate(sgkf.split(df, y, g)):
        r = all_metrics(y[te], np.clip(hs[te], 0, 1), g[te]); r["fold"] = k; rows.append(r)
    table["GeometricHeuristic"], means["GeometricHeuristic"] = summarize("h", pd.DataFrame(rows))
    rng = np.random.default_rng(SEED)
    rows = []
    for k, (tr, te) in enumerate(sgkf.split(df, y, g)):
        r = all_metrics(y[te], rng.random(len(te)), g[te]); r["fold"] = k; rows.append(r)
    table["RandomRanking"], means["RandomRanking"] = summarize("r", pd.DataFrame(rows))
    pd.DataFrame(table).T.to_csv(os.path.join(RES, "E1_model_comparison_object_split.csv"))
    pd.DataFrame(means).T.to_csv(os.path.join(RES, "E1_E2_means.csv"))
    print(pd.DataFrame(table).T[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "top1_success"]].to_string())

    # ---------------- E3 ablation (XGBoost)
    groups_ = {"RAW (slides' direct inputs)": RAW, "RAW+OBJ": RAW + OBJ, "RAW+OBJ+GEOM": RAW + OBJ + GEOM,
               "ALL (RAW+OBJ+GEOM+JAW)": ALL, "INVARIANT only (no raw pose)": INVARIANT, "JAW only": JAW}
    abl = {}
    for gname, feats in groups_.items():
        r, _ = cv_eval(df, feats, xgb, sgkf)
        rr, _ = cv_eval(df, feats, xgb, skf, groups=False) if gname.startswith(("RAW (", "ALL")) else (r.iloc[:0], None)
        abl[gname] = {"n_features": len(feats), "object_split_auc": r.roc_auc.mean(), "object_split_auc_std": r.roc_auc.std(),
                      "random_split_auc": rr.roc_auc.mean() if len(rr) else np.nan, "object_split_top1": r.top1_success.mean(),
                      "object_split_f1": r.f1.mean()}
        print(f"  ablation {gname:32s} AUC obj {r.roc_auc.mean():.3f} rand {rr.roc_auc.mean() if len(rr) else float('nan'):.3f} top1 {r.top1_success.mean():.3f}")
    pd.DataFrame(abl).T.to_csv(os.path.join(RES, "E3_feature_ablation.csv"))

    # ---------------- E4 final model on a held-out object split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(df, y, g))
    tr_objs = np.unique(g[tr]); rng.shuffle(tr_objs)
    cal_objs = set(tr_objs[: len(tr_objs) // 5])
    fit_idx = np.array([i for i in tr if g[i] not in cal_objs]); cal_idx = np.array([i for i in tr if g[i] in cal_objs])
    # small hyper-parameter search with inner object-grouped CV (no test objects touched)
    grid = [dict(max_depth=d, learning_rate=lr, n_estimators=n) for d in (4, 6, 8) for lr, n in ((0.05, 500), (0.1, 300))]
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    sub = df.iloc[fit_idx].reset_index(drop=True)
    best, best_auc = None, -1
    for prm in grid:
        r, _ = cv_eval(sub, ALL, lambda prm=prm: xgb(**prm), inner)
        if r.roc_auc.mean() > best_auc: best, best_auc = prm, r.roc_auc.mean()
    print("best params", best, round(best_auc, 4))
    final = xgb(**best).fit(df[ALL].values[fit_idx], y[fit_idx])
    iso = IsotonicRegression(out_of_bounds="clip").fit(final.predict_proba(df[ALL].values[cal_idx])[:, 1], y[cal_idx])
    p_raw = final.predict_proba(df[ALL].values[te])[:, 1]
    p_cal = iso.predict(p_raw)
    m_raw, m_cal = all_metrics(y[te], p_raw, g[te]), all_metrics(y[te], p_cal, g[te])
    # threshold chosen on calibration objects to maximise F1 (not on test)
    pc = iso.predict(final.predict_proba(df[ALL].values[cal_idx])[:, 1])
    thrs = np.linspace(0.1, 0.9, 81)
    from sklearn.metrics import f1_score
    thr = float(thrs[np.argmax([f1_score(y[cal_idx], pc >= t) for t in thrs])])
    m_thr = all_metrics(y[te], p_cal, g[te], thr=thr)
    joblib.dump({"model": final, "calibrator": iso, "features": ALL, "threshold": thr, "params": best,
                 "test_objects": sorted(set(g[te])), "train_objects": sorted(set(g[tr]))},
                os.path.join(RES, "final_model.joblib"))
    json.dump({"params": best, "inner_cv_auc": best_auc, "test_raw": m_raw, "test_calibrated": m_cal,
               "f1_threshold": thr, "test_calibrated_at_thr": m_thr, "n_test_objects": int(len(set(g[te]))),
               "n_test_grasps": int(len(te))}, open(os.path.join(RES, "E4_final_test.json"), "w"), indent=1)
    pd.DataFrame({"object_id": g[te], "kind": df.kind.values[te], "y": y[te], "p_raw": p_raw, "p_cal": p_cal}).to_csv(
        os.path.join(RES, "E4_test_predictions.csv"), index=False)
    print("TEST (unseen objects) raw:", {k: round(v, 3) for k, v in m_raw.items()})
    print("TEST calibrated:", {k: round(v, 3) for k, v in m_cal.items()}, "thr", thr)

    # ---------------- figures
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    cm = confusion_matrix(y[te], (p_cal >= thr).astype(int))
    ax[0].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax[0].set_xticks([0, 1], ["fail", "success"]); ax[0].set_yticks([0, 1], ["fail", "success"])
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("simulated"); ax[0].set_title(f"Confusion matrix (thr={thr:.2f})")
    for name in ["XGBoost", "LightGBM", "RandomForest", "MLP", "LogisticRegression"]:
        fpr, tpr, _ = roc_curve(y, oofs[name]); ax[1].plot(fpr, tpr, lw=1.4, label=f"{name}")
        pr, rc, _ = precision_recall_curve(y, oofs[name]); ax[2].plot(rc, pr, lw=1.4, label=name)
    ax[1].plot([0, 1], [0, 1], "k:", lw=.8); ax[1].set_title("ROC (object-disjoint OOF)"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend(fontsize=7, frameon=False)
    ax[2].axhline(y.mean(), color="k", ls=":", lw=.8); ax[2].set_title("Precision-Recall"); ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision")
    for pp, lab in ((p_raw, "XGBoost raw"), (p_cal, "XGBoost + isotonic")):
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pp, bins) - 1, 0, 9)
        xs = [pp[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]; ys = [y[te][idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
        ax[3].plot(xs, ys, "o-", ms=3, label=lab)
    ax[3].plot([0, 1], [0, 1], "k:", lw=.8); ax[3].set_title("Reliability (unseen objects)"); ax[3].set_xlabel("predicted P(success)"); ax[3].set_ylabel("observed success rate"); ax[3].legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_eval_curves.png")); plt.close()

    ab = pd.DataFrame(abl).T
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    yy = np.arange(len(ab))
    ax.barh(yy + 0.2, ab.random_split_auc, 0.4, color="#c9c9c9", label="random split (leaky)")
    ax.barh(yy - 0.2, ab.object_split_auc, 0.4, color="#2a6fdb", label="object-disjoint split")
    ax.set_yticks(yy, ab.index); ax.invert_yaxis(); ax.set_xlim(0.5, 1); ax.set_xlabel("ROC-AUC (XGBoost, 5-fold)")
    for i, (a_, b_) in enumerate(zip(ab.object_split_auc, ab.random_split_auc)): ax.text(a_ + .005, i - .2, f"{a_:.3f}", va="center", fontsize=7)
    ax.legend(frameon=False, fontsize=7, loc="lower right"); ax.set_title("Feature-group ablation & leakage check")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_ablation.png")); plt.close()
    print(f"done {time.time()-t0:.0f}s")
