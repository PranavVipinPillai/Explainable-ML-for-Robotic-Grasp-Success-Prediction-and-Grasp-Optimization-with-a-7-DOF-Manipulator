"""Download the Objaverse meshes for the 500 GraspGen objects in subset/uuids_subset.txt.

Run on Windows from the graspgen folder, with the grasp environment active:
    python download_meshes.py
Safe to re-run: objects already in meshes/ are skipped. Writes meshes/map_uuid_to_path.json.
"""
import json
import os
import shutil

import objaverse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "meshes")
os.makedirs(OUT, exist_ok=True)
uuids = [u.strip() for u in open(os.path.join(HERE, "subset", "uuids_subset.txt")) if u.strip()]
map_path = os.path.join(OUT, "map_uuid_to_path.json")
done = json.load(open(map_path)) if os.path.exists(map_path) else {}
todo = [u for u in uuids if u not in done or not os.path.exists(done[u])]
print(f"{len(uuids)} objects in subset, {len(uuids) - len(todo)} already downloaded, {len(todo)} to go")

for start in range(0, len(todo), 25):
    batch = todo[start:start + 25]
    try:
        paths = objaverse.load_objects(uids=batch, download_processes=4)
    except Exception as e:
        print("batch failed, will retry next run:", e)
        continue
    for uid, src in paths.items():
        if not src or not os.path.exists(src):
            continue
        dst = os.path.join(OUT, uid + os.path.splitext(src)[1])
        shutil.copy2(src, dst)
        done[uid] = dst
        try:
            os.remove(src)  # free the copy in the objaverse cache
        except OSError:
            pass
    json.dump(done, open(map_path, "w"), indent=1)
    print(f"{len(done)} / {len(uuids)} downloaded")

missing = [u for u in uuids if u not in done]
print("Finished." if not missing else f"Finished with {len(missing)} missing - just run the script again.")
