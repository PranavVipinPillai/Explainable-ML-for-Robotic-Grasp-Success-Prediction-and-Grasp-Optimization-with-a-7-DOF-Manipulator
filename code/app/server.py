"""Localhost web app:  python app/server.py   ->  opens http://127.0.0.1:5000

Panels
  1. Test one object        ML prediction vs PyBullet simulation (+ video, + optional live PyBullet window)
  2. Test all objects       every library object, overall validation, then learns tabletop calibration
  3. Test unseen objects    unlocked after (2); pick which never-seen objects to test
"""
import json
import multiprocessing as mp
import os
import sys
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402
from flask import Flask, abort, jsonify, request, send_from_directory  # noqa: E402

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"))
JOBS = {}
BUSY = threading.Lock()
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))
MODELS = ("robot", "floating")


def all_path(model, group="library"):
    return os.path.join(engine.APP_DIR, f"test_all_{model}{'' if group == 'library' else '_' + group}.json")


def unseen_path(model, group="unseen"):
    return os.path.join(engine.APP_DIR, f"test_unseen_{model}{'' if group == 'unseen' else '_' + group}.json")


def _model(d):
    m = (d or {}).get("model", "robot")
    if m not in MODELS or (m == "robot" and not engine.robot_model_available()):
        m = "floating"
    return m


def _save(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def _run(job, ids, cfg, kind):
    try:
        with ProcessPoolExecutor(max_workers=1 if kind == "single" else WORKERS) as ex:
            futs = {ex.submit(engine.evaluate_object, oid, cfg): oid for oid in ids}
            for f in as_completed(futs):
                try:
                    job["results"].append(f.result())
                except Exception as e:
                    job["results"].append({"object_id": futs[f], "status": "error", "message": str(e)})
                job["done"] += 1
        job["results"].sort(key=lambda r: r["object_id"])
        if kind == "single":
            r = job["results"][0]
            if job.get("gui") and r.get("status") == "ok":
                mp.Process(target=engine.run_gui_episode, args=(r["object_id"], cfg, r["best"]["cand"]), daemon=True).start()
                r["gui_started"] = True
        else:
            idx = {o["object_id"]: o for o in engine.object_index()}
            summary = {"all": engine.aggregate(job["results"])}
            for split in ("training", "held-out", "unseen"):
                rs = [r for r in job["results"] if idx[r["object_id"]]["split"] == split]
                if rs:
                    summary[split] = engine.aggregate(rs)
            job["summary"] = summary
            g = cfg.get("group", "library" if kind == "all" else "unseen")
            if kind == "all":
                calib = cfg["model"] == "floating" and g == "library"
                job["calibration"] = engine.fit_tabletop_calibration(job["results"]) if calib else None
                _save(all_path(cfg["model"], g), {k: job[k] for k in ("results", "summary", "calibration", "cfg")} | {"finished": time.time()})
            else:
                _save(unseen_path(cfg["model"], g), {"results": job["results"], "summary": summary, "cfg": cfg, "finished": time.time()})
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)
    finally:
        job["finished"] = time.time()
        BUSY.release()


def _start(kind, ids, cfg, gui=False):
    if not BUSY.acquire(blocking=False):
        abort(409, "Another test is still running - wait for it to finish.")
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, kind=kind, status="running", done=0, total=len(ids), results=[], started=time.time(),
               cfg=cfg, gui=gui, finished=None)
    JOBS[jid] = job
    threading.Thread(target=_run, args=(job, ids, cfg, kind), daemon=True).start()
    return jsonify(job_id=jid, total=len(ids))


# ----------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/objects")
def objects():
    return jsonify(objects=engine.object_index(), workers=WORKERS, robot_model=engine.robot_model_available(),
                   real=engine.real_available(),
                   test_all_done={m: os.path.exists(all_path(m)) for m in MODELS}, calibrated=os.path.exists(engine.RECAL_PATH))


@app.post("/api/test_object")
def test_object():
    d = request.get_json(force=True)
    oid = d.get("object_id", "").strip()
    known = {o["object_id"] for o in engine.object_index()}
    if oid not in known:
        # accept short forms like "1", "obj1", "new 3"
        num = "".join(ch for ch in oid if ch.isdigit())
        pref = "new_" if oid.lower().startswith("new") else "real_" if oid.lower().startswith("real") else "obj_"
        oid = f"{pref}{int(num):04d}" if num else oid
        if oid not in known:
            abort(404, f"Unknown object '{d.get('object_id')}'.")
    cfg = dict(render=bool(d.get("video", True)), n_trials=int(d.get("n_trials", 5)), top_k=int(d.get("top_k", 10)),
               model=_model(d))
    return _start("single", [oid], cfg, gui=bool(d.get("gui", False)))


@app.post("/api/test_all")
def test_all():
    d = request.get_json(force=True) or {}
    group = "real" if d.get("group") == "real" and engine.real_available() else "library"
    ids = [o["object_id"] for o in engine.object_index() if o["group"] == group]
    if d.get("limit"):
        ids = ids[: int(d["limit"])]
    m = _model(d)
    # the floating model is tested raw here, then recalibrated from these results; the robot model is used as trained
    return _start("all", ids, dict(render=False, use_recal=False, n_trials=int(d.get("n_trials", 5)), model=m, group=group))


@app.post("/api/test_unseen")
def test_unseen():
    d = request.get_json(force=True) or {}
    m = _model(d)
    group = "real" if d.get("group") == "real" else "unseen"
    if group == "unseen" and m == "floating" and not os.path.exists(all_path("floating")):
        abort(409, "With the floating model, run 'Test all objects' first (it calibrates the model to the table).")
    allowed = {o["object_id"] for o in engine.object_index()
               if (o["group"] == "unseen" if group == "unseen" else (o["group"] == "real" and o["split"] == "unseen"))}
    ids = [i for i in d.get("object_ids", []) if i in allowed]
    if not ids:
        abort(400, "Select at least one unseen object.")
    return _start("unseen", ids, dict(render=False, use_recal=True, n_trials=int(d.get("n_trials", 5)), model=m, group=group))


@app.get("/api/job/<jid>")
def job(jid):
    j = JOBS.get(jid)
    if not j:
        abort(404)
    return jsonify({k: v for k, v in j.items()})


@app.get("/api/saved/<which>/<model>")
def saved(which, model):
    if model not in MODELS:
        return jsonify(None)
    g = request.args.get("group", "")
    path = {"all": all_path(model, "real" if g == "real" else "library"),
            "unseen": unseen_path(model, "real" if g == "real" else "unseen")}.get(which)
    if not path or not os.path.exists(path):
        return jsonify(None)
    return jsonify(json.load(open(path)))


@app.get("/media/<path:name>")
def media(name):
    return send_from_directory(engine.MEDIA, name)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
def err(e):
    return jsonify(error=e.description), e.code


if __name__ == "__main__":
    mp.freeze_support()
    port = int(os.environ.get("PORT", 5000))
    print("Indexing objects ..."); engine.object_index()
    url = f"http://127.0.0.1:{port}"
    print(f"\n  Grasp app running at {url}   (Ctrl+C to stop)\n")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
