# How the pipeline works

Everything runs top to bottom in `DieselWarriors.ipynb`.

```mermaid
flowchart TD
    logs[Well logs, one row per depth] --> agg[Per-well mean, std, min, max]
    hist[Monthly production history] --> target[3-year cumulative oil]
    target --> nn[Neighbor features]
    agg --> feat[90 features per well]
    nn --> feat
    feat --> ridge[Ridge on selected features]
    feat --> xgb[XGBoost on all features]
    feat --> q[XGBoost quantile models: P10, P50, P90]
    ridge --> ens[Weighted ensemble]
    xgb --> ens
    ens --> point[Point prediction]
    q --> real[100 realizations]
    point --> sol[solution.csv]
    real --> sol
```

## Stages

| Stage | Notebook code | What it does |
|---|---|---|
| Aggregate logs | `aggregate_well_logs` | Reduces each well's depth readings to four statistics per column, plus its X/Y location |
| Target | `get_3yr_cumulative_oil` | Cumulative oil at month 36 minus month 0. Every producing well has at least 72 monthly records, so none is cut short |
| Neighbor features | `add_nn_features` | Distance to the nearest producing well, and the average production of the nearest 3, 8 and 15 wells, weighted by inverse distance |
| Preprocessing | `make_preprocess_ridge`, `make_preprocess_xgb` | Fills missing log values with an iterative imputer. Ridge also gets scaling and feature selection |
| Models | `make_point_models` | Ridge (alpha 20) and XGBoost (3,500 trees, depth 6), both trained on log(1 + barrels) |
| Weights | 5-fold CV | Each model is weighted by the inverse of its cross-validated mean squared error |
| Uncertainty | `make_q` | Three XGBoost quantile models. Each realization draws a random position between P10, P50 and P90 |

## Design decisions

- **Neighbor production as a feature.** Nearby wells share geology, so their output is informative. It is also an easy way to leak the answer, so a well is never its own neighbor. In validation, neighbors come only from the training wells.
- **Preprocessing is refit inside every fold.** The imputer, scaler and feature selector never see validation wells.
- **Log-scale training, barrel-scale scoring.** Production is skewed, so the models fit logs. The competition scores squared error in barrels, so model comparison and weights use barrels.
- **Two different models.** With 71 wells and 90 features, a regularized linear model and a tree ensemble tend to make different mistakes, which averaging reduces.

## Limitations

- **Few wells.** The holdout has 15 wells, so its R² is a rough estimate.
- **The uncertainty range is too narrow.** Realizations are interpolated between P10 and P90 and never go outside them, so the lowest and highest 10% of outcomes are missing.
- **Point predictions and realizations come from different models.** For wells 77, 79 and 83, the point prediction falls below all 100 realizations.
- **Uncertainty was not checked for coverage.** We did not measure how often held-out wells fall inside P10 to P90.
- **The sand map is unused.** `2d_sand_proportion.npy` could give a geological signal at each well location.

The notebook's introduction describes the plan from the start of the event, including a neural network, a geology constraint, a calibration step and dropout-based uncertainty. The final code does not include those. This page describes what the code does.
