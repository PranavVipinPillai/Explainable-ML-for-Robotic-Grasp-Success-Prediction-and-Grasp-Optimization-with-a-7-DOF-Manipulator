"""Step 4 - explainability on UNSEEN test objects.

  * SHAP (TreeExplainer) global importance, beeswarm, dependence plots, two local waterfalls
  * SHAP aggregated by feature group (RAW / OBJ / GEOM / JAW)
  * cross-check: permutation importance (ROC-AUC drop) - do two independent methods agree?
"""
import json, os, sys, warnings
import joblib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.features import RAW, OBJ, GEOM, JAW

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")

if __name__ == "__main__":
    B = joblib.load(os.path.join(RES, "final_model.joblib"))
    model, feats = B["model"], B["features"]
    df = pd.read_csv(os.path.join(ROOT, "data", "features.csv"))
    te = df[df.object_id.isin(B["test_objects"])].reset_index(drop=True)
    X, y = te[feats], te.object_in_gripper.values
    Xs = X.sample(min(4000, len(X)), random_state=0)

    expl = shap.TreeExplainer(model)
    sv = expl(Xs)
    imp = pd.Series(np.abs(sv.values).mean(0), index=feats).sort_values(ascending=False)

    pi = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1)
    perm = pd.Series(pi.importances_mean, index=feats)
    rho = spearmanr(imp.values, perm[imp.index].values).correlation
    top10_overlap = len(set(imp.index[:10]) & set(perm.sort_values(ascending=False).index[:10]))
    grp = {"RAW": RAW, "OBJ": OBJ, "GEOM": GEOM, "JAW": JAW}
    gshare = {k: float(imp[v].sum() / imp.sum()) for k, v in grp.items()}
    # direction of effect: correlation between feature value and its SHAP value
    direction = {f: float(np.corrcoef(Xs[f].values, sv.values[:, i])[0, 1]) if Xs[f].std() > 0 else 0.0
                 for i, f in enumerate(feats)}
    out = pd.DataFrame({"mean_abs_shap": imp, "perm_auc_drop": perm[imp.index],
                        "value_shap_corr": pd.Series(direction)[imp.index]})
    out.to_csv(os.path.join(RES, "E5_shap_importance.csv"))
    json.dump({"spearman_shap_vs_perm": rho, "top10_overlap": top10_overlap, "group_share_of_shap": gshare},
              open(os.path.join(RES, "E5_shap_summary.json"), "w"), indent=1)
    print(out.head(15).round(4).to_string()); print("spearman", round(rho, 3), "top10 overlap", top10_overlap, gshare)

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP - what drives P(success) on unseen objects"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_shap_beeswarm.png"), bbox_inches="tight"); plt.close("all")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    t = imp.head(12)[::-1]
    ax[0].barh(t.index, t.values, color="#2a6fdb"); ax[0].set_title("mean |SHAP| (log-odds)")
    ax[1].barh(t.index, perm[t.index].values, color="#e07a2a"); ax[1].set_title(f"permutation AUC drop  (Spearman ρ={rho:.2f})")
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_importance_shap_vs_perm.png")); plt.close()

    top = list(imp.index[:4])
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for a, f in zip(ax, top):
        i = feats.index(f)
        a.scatter(Xs[f], sv.values[:, i], s=3, alpha=.4, c=Xs[f], cmap="viridis")
        a.axhline(0, color="k", lw=.6); a.set_xlabel(f); a.set_ylabel("SHAP"); a.spines[["top", "right"]].set_visible(False)
    plt.suptitle("SHAP dependence of the four most important features"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_shap_dependence.png")); plt.close()

    pr = model.predict_proba(Xs)[:, 1]
    ys = te.loc[Xs.index, "object_in_gripper"].values
    for tag, idx in (("success", int(np.argmax(np.where(ys == 1, pr, -1)))), ("failure", int(np.argmax(np.where(ys == 0, pr, -1))))):
        plt.figure(); shap.plots.waterfall(sv[idx], max_display=10, show=False)
        plt.title(f"Local explanation - simulated {tag}, P={pr[idx]:.2f}"); plt.tight_layout()
        plt.savefig(os.path.join(FIG, f"fig_shap_waterfall_{tag}.png"), bbox_inches="tight"); plt.close("all")
