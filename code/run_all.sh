#!/usr/bin/env bash
# Full reproducible pipeline (~25 min on 2 CPU cores). Every step writes to data/, results/, figures/.
set -euo pipefail
cd "$(dirname "$0")"
W=${WORKERS:-2}
python scripts/01_generate_dataset.py --n_objects 300 --grasps_per_object 150 --workers $W   # labelled grasps (GraspGen protocol)
python scripts/02_extract_features.py --workers $W                                           # 41 features / grasp
python scripts/03_train_evaluate.py                                                          # E1-E4 model comparison, ablation, final model
python scripts/04_explain.py                                                                 # E5 SHAP + permutation cross-check
python scripts/05_robot_validation.py --n_objects 150 --n_candidates 400 --workers $W        # E6 full-arm execution on new objects
python scripts/06_analyze_validation.py                                                      # strategy comparison + statistics
python scripts/07_demo_video.py                                                              # figures/demo.mp4 + demo.gif
python scripts/08_generate_tabletop_dataset.py --workers $W                                  # robot-labelled tabletop data (~20 min)
python scripts/09_train_robot_model.py                                                       # E7-E9 robot-trained model vs calibration
