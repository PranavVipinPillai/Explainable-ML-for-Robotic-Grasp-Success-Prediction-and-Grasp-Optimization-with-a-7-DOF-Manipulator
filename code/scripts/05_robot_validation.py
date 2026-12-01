"""Step 5 - closed-loop validation with the full 7-DOF Panda on a table (slides 4-5, Novelty 2+3).

For every NEW object (meshes never used in training) placed at a random pose on the table:
  1. generate G1..Gn candidate grasps (object frame) and extract features
  2. predict calibrated P(success); robustness score = mean P over small pose perturbations
  3. run the four feasibility checks (table / width / reach / collision) -> feasible set F
  4. EXECUTE EVERY feasible candidate with the arm and record the real outcome
  5. also label each candidate with the floating-gripper protocol (= how training labels were made)
Because all feasible candidates are executed, all selection strategies are compared on identical
candidates and outcomes (paired comparison), and P(success) can be checked against reality.
"""
import argparse, json, os, sys, time, warnings
from multiprocessing import Pool
import joblib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from graspml.features import ALL, ObjectGeometry, grasp_features
from graspml.objects import build_object_library, load_mesh
from graspml.robot import TabletopScene
from graspml.sampling import perturb, sample_grasps
from graspml.sim import GraspLabeler

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def run(args):
    metas, n_cand, n_pert, seed = args
    B = joblib.load(os.path.join(RES, "final_model.joblib"))
    model, iso = B["model"], B["calibrator"]
    predict = lambda F: iso.predict(model.predict_proba(F)[:, 1])
    rng = np.random.default_rng(seed)
    scene, lab = TabletopScene(), GraspLabeler()
    rows = []
    for m in metas:
        mesh = load_mesh(m["mesh"])
        geo = ObjectGeometry(mesh, scale=m["scale"], apply_scale=False)
        lab.load_object(m["mesh"], mesh.volume)
        To = scene.place_object(m["mesh"], mesh, rng)
        Ts = sample_grasps(mesh, n_cand, rng)
        F = grasp_features(geo, Ts)
        P = predict(F)
        Pr = np.mean([predict(grasp_features(geo, np.array([perturb(T, rng) for T in Ts]))) for _ in range(n_pert)], axis=0)
        we = F[:, ALL.index("width_exceeds_jaw")]
        heur = (F[:, ALL.index("jaw_frac")] > 0) * F[:, ALL.index("jaw_antipodal")] * (we == 0) \
            * (F[:, ALL.index("palm_collision_pts")] == 0) * (F[:, ALL.index("finger_collision_pts")] == 0)
        for k, T in enumerate(Ts):
            Tw = To @ T
            ok, reason, qg, qp = scene.feasibility(Tw, we[k])
            outcome = scene.execute(Tw, qp) if ok else 0
            rows.append(dict(object_id=m["object_id"], kind=m["kind"], cand=k, p=P[k], p_robust=Pr[k], heuristic=heur[k],
                             feasible=int(ok), reason=reason, executed_success=outcome,
                             floating_label=lab.evaluate(T)["label"]))
    scene.close(); lab.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_objects", type=int, default=80)
    ap.add_argument("--n_candidates", type=int, default=120)
    ap.add_argument("--n_perturb", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    n = a.n_objects
    meta = build_object_library(os.path.join(ROOT, "data", "objects_validation"), n_blobs=int(n * .6), n_box=int(n * .15),
                                n_cyl=int(n * .15), n_ell=n - int(n * .6) - 2 * int(n * .15), seed=7, blob_start=500, prefix="new")
    t0 = time.time()
    chunks = [meta[i::a.workers * 4] for i in range(a.workers * 4)]
    with Pool(a.workers) as pool:
        rows = [r for part in pool.map(run, [(c, a.n_candidates, a.n_perturb, 100 + i) for i, c in enumerate(chunks)]) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "E6_robot_candidates.csv"), index=False)
    print(f"{len(df)} candidates on {df.object_id.nunique()} new objects in {time.time()-t0:.0f}s; "
          f"feasible {df.feasible.mean():.2f}; executed success among feasible {df[df.feasible==1].executed_success.mean():.3f}")
