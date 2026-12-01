# Explainable Machine Learning for Robotic Grasp Success Prediction and Grasp Optimization with a 7-DOF Manipulator

**Repository:** https://github.com/PranavVipinPillai/Explainable-ML-for-Robotic-Grasp-Success-Prediction-and-Grasp-Optimization-with-a-7-DOF-Manipulator

**Team No. 29** (Dept. of Mechanical Engineering, Amrita School of Engineering, Bengaluru): Pranav Vipin Pillai (BL.EN.U4RAE24045), Y Revanth Saiteja (BL.EN.U4RAE24061)  
**Supervisor:** K Prakash Marimuthu

We predict, before the robot moves, whether a Franka Panda arm will lift an object with a given grasp, and we use
that prediction to pick a grasp the arm can actually execute. The model is XGBoost on 38 interpretable geometric
features, explained with SHAP, checked against full 7-DOF robot executions in PyBullet, and retrained on the
robot's own outcomes. It is evaluated on 407 real objects from NVIDIA's GraspGen dataset.

## What the project does
1. Builds labelled grasp data in PyBullet (GraspGen/ACRONYM shake-test protocol): synthetic objects and real
   GraspGen objects.
2. Computes 38 features per grasp (pose, object shape, grasp geometry, what the jaws enclose) + 6 table features.
3. Trains XGBoost and compares it with LightGBM, random forest, MLP, logistic regression, a geometric rule and
   random scoring, using object-disjoint cross-validation (no object appears in both train and test).
4. Explains the model with SHAP and permutation importance.
5. Selects grasps that are both likely to succeed and feasible for the arm (reach, table, width, collision).
6. Executes the chosen grasp with the full Panda and compares predicted vs actual success.
7. Retrains the model on the robot's own outcomes (robot-trained model, M4).
8. Includes a localhost web app that shows the prediction next to the simulated robot, object by object.

## Main results
Real GraspGen objects (407 objects, 162,659 grasps, object-disjoint 5-fold CV):

| Method | ROC-AUC | F1 | Top-1 success |
|---|---|---|---|
| **XGBoost (ours)** | **0.827** | 0.858 | **91.9%** |
| LightGBM | 0.830 | 0.858 | 90.9% |
| Random forest | 0.823 | 0.861 | 89.2% |
| MLP | 0.787 | 0.838 | 86.0% |
| Logistic regression | 0.765 | 0.847 | 84.0% |
| Geometric rule | 0.652 | 0.709 | 78.1% |
| Random | 0.497 | 0.591 | 73.5% |

Held-out test (82 unseen objects, 32,800 grasps): AUC 0.839, F1 0.879, top-1 92.7%.

Full Panda on a table, 41 unseen real objects (GraspGen's official validation split, 122 placements):

| | M0 floating model | M1 + calibration | **M4 robot-trained (ours)** |
|---|---|---|---|
| ROC-AUC | 0.778 | 0.809 | **0.950** |
| Brier score | 0.153 | 0.106 | **0.066** |
| Pick success | 83.6% | 82.0% | **86.1%** (oracle 89.3%) |

Over 611 cross-validated placements, M4 picks a successful grasp 88.1% of the time vs 85.9% for M1
(McNemar p = 0.019).

Synthetic objects (150 unseen objects, full arm): ML + feasibility 75.3% pick success vs 52.0% for the geometric
rule, 24.9% for a random feasible grasp and 10.0% for ML without feasibility checks (oracle 87.3%).

Result tables are in `results/`, figures in `results/figures/`, website screenshots in `results/screenshots/`.

## Install
Python 3.10 or 3.11. On Linux/macOS:
```bash
pip install -r requirements.txt
```
On Windows, `pybullet` has no pre-built wheel for pip, so install it with conda first:
```bash
conda create -n grasp -c conda-forge python=3.11 pybullet
conda activate grasp
pip install numpy pandas scikit-learn xgboost lightgbm shap trimesh scipy matplotlib joblib pillow flask
```

## How to run
All code is in `code/`. Run commands from inside that folder.

**Reproduce the synthetic results** (about 45 minutes on 2 CPU cores). This generates the dataset, trains every
model, runs the robot validation and writes `code/results/` and `code/figures/`:
```bash
cd code
bash run_all.sh
```

| Step | Script | Output |
|---|---|---|
| Labelled grasps | `scripts/01_generate_dataset.py` | `data/grasps.npz`, `data/objects/` |
| Features (38) | `scripts/02_extract_features.py` | `data/features.csv` |
| Model comparison, ablation, final model | `scripts/03_train_evaluate.py` | `results/E1-E4*` |
| SHAP explanations | `scripts/04_explain.py` | `results/E5*` |
| Full-arm execution on new objects | `scripts/05_robot_validation.py` | `results/E6_robot_candidates.csv` |
| Strategy comparison + statistics | `scripts/06_analyze_validation.py` | `results/E6_strategy_comparison.csv` |
| Robot-labelled tabletop data | `scripts/08_generate_tabletop_dataset.py` | `data/tabletop_*.csv` |
| Robot-trained model (M0-M4) | `scripts/09_train_robot_model.py` | `results/E7-E9*` |

**Reproduce the real GraspGen ML results (fast route, no simulation needed).** Download the feature files from the
Google Drive link in `data/README.md` into `code/real_graspgen/data/`, then:
```bash
cd code/real_graspgen
python scripts/03_train_evaluate.py      # model comparison, ablation, held-out test   -> results/E1-E4
TT_TRAIN=tabletop_gg_train.csv TT_TEST=tabletop_gg_valid.csv python scripts/09_train_robot_model.py   # M0-M4 -> results/E7-E9
```
(On Windows PowerShell, set the variables first: `$env:TT_TRAIN="tabletop_gg_train.csv"; $env:TT_TEST="tabletop_gg_valid.csv"`.)

**Full real-object pipeline from raw data** (several hours; needs the GraspGen shard and Objaverse meshes, see
`data/README.md`):
1. `code/real_graspgen/prepare/download_meshes.py`: download the Objaverse meshes for the selected objects.
2. `code/real_graspgen/prepare/process_all.py`: align each mesh to GraspGen's grasp frame by ICP on the recorded
   finger contacts; 407 of 500 objects pass (median error 1.0 mm).
3. `code/scripts/00_prepare_graspgen.py`: build `grasps.npz` and the object list from the aligned meshes.
4. `code/real_graspgen/scripts/10_vhacd_objects.py`: convex decomposition for PyBullet collisions.
5. `code/real_graspgen/scripts/02_extract_features.py`: 38 features per grasp.
6. `code/real_graspgen/scripts/11_tabletop_graspgen.py`: full-Panda executions on a table (robot labels).
7. The two training scripts above.

**Website** (after the synthetic data exists in `code/data/`):
```bash
cd code
python app/server.py                     # opens http://localhost:5000
```

## Repository layout
```
README.md            this file
PROJECT_INFO.docx    project information form
requirements.txt     Python libraries
code/                src/graspml (library), scripts/ (synthetic pipeline), real_graspgen/ (real-object pipeline), app/ (website)
data/                small data samples + download links for the full data
results/             result tables (synthetic/, real_graspgen/), figures/, screenshots/, trained models/
paper/               draft paper (.docx + .pdf)
slides/              presentation (.pptx + .pdf)
```

## Data licence note
GraspGen grasps are from NVIDIA's PhysicalAI-Robotics-GraspGen dataset. Object meshes come from Objaverse and are
not redistributed here; the scripts download them from the original source.
