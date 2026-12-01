# Results

Every file here was produced by the code in `code/`.

| Folder | Contents | Produced by |
|---|---|---|
| `real_graspgen/` | E1-E4 model comparison, ablation, held-out test; E7-E9 robot-trained model (407 real objects) | `code/real_graspgen/scripts/03_train_evaluate.py`, `09_train_robot_model.py` |
| `synthetic/` | E1-E6 model comparison, SHAP, robot validation and strategy comparison; E7-E9 robot-trained model | `code/scripts/03`-`09` |
| `figures/` | `real_*.png` and `synthetic_*.png` plots, `demo.gif` / `demo.mp4` robot demo | same scripts, `07_demo_video.py` |
| `screenshots/` | The localhost web app: real-object list, a mug prediction vs robot, the unseen-object test | `code/app/server.py` |
| `models/` | Trained XGBoost models (floating and robot-trained, synthetic and real) | `03_train_evaluate.py`, `09_train_robot_model.py` |

Key files:
- `real_graspgen/E1_E2_means.csv`: AUC, F1, Brier, top-1 for all 7 methods (object-disjoint CV)
- `real_graspgen/E3_feature_ablation.csv`: feature-group ablation
- `real_graspgen/E4_final_test.json`: held-out test metrics
- `real_graspgen/E8_tabletop_unseen.json`: M0-M4 on 41 unseen real objects with the full Panda
- `real_graspgen/E7_tabletop_cv.csv`: M0-M4 cross-validated over 611 placements
- `synthetic/E6_strategy_comparison.csv`: grasp-selection strategies on the robot, with McNemar tests
