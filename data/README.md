# Data

The full data is larger than GitHub's 25 MB upload limit, so this folder holds small samples and links.

## Files here
| File | What it is |
|---|---|
| `sample_real_graspgen_features.csv` | All 400 grasps of 5 real objects (mug, guitar, airplane, elephant, chair): 38 features + GraspGen label (`object_in_gripper`) |
| `sample_synthetic_features.csv` | All grasps of 10 synthetic objects: 38 features + simulation label per grasp |
| `sample_real_tabletop_features.csv` | All robot-executed grasps of 5 real GraspGen test objects: features, table features, robot label (`robot_success`) |
| `real_objects_list.json` | The 407 real GraspGen objects used (Objaverse id, category, train/valid split) |

## Full feature data (Google Drive)


`full_feature_data.zip` (69 MB) contains:
- `real_graspgen_data/features.csv`: 162,659 grasps on 407 real objects, 38 features + GraspGen label
- `real_graspgen_data/tabletop_gg_train.csv`, `tabletop_gg_valid.csv`: full-Panda tabletop executions
  (29,579 train grasps on 308 objects; 4,979 test grasps on 41 objects)
- `synthetic_data/features.csv`, `grasps.npz`, `tabletop_library.csv`, `tabletop_unseen.csv`: synthetic data

Put the `real_graspgen_data` files in `code/real_graspgen/data/` and the `synthetic_data` files in `code/data/`.
The synthetic data can also be regenerated from scratch with `code/run_all.sh`.

## Original sources
- GraspGen grasps (franka_panda, shard 0): https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GraspGen
- Object meshes: Objaverse (https://objaverse.allenai.org), downloaded by `code/real_graspgen/prepare/download_meshes.py`.
  Meshes are not redistributed here.

## Labels
- Synthetic and GraspGen labels: a floating Panda gripper closes, lifts and shakes the object; 1 = still held.
- Robot labels (`robot_success`): the full 7-DOF Panda plans with inverse kinematics, grasps the object from a
  table and lifts it in PyBullet; 1 = lifted.
- Real GraspGen data is 72.2% positive; robot tabletop test data is 76.2% positive.
