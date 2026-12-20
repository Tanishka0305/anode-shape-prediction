# Data-Driven Anode Shape Prediction in Electrochemical Machining (ECM)

A machine-learning **surrogate model** that predicts the full anode shape (trench profile) produced by
electrochemical machining, directly from the process inputs. It replaces a full COMSOL simulation with a
prediction that takes milliseconds.

![Predicted vs COMSOL profiles for a held-out combination](images/heldout_profiles_V35_k20.png)
*Held-out case V = 35, k = 20 (never seen in training): COMSOL profile (black), MLP surrogate (red), linear baseline (blue).*

## Problem

In ECM, the shape that gets machined into the workpiece depends on the voltage, the electrolyte
conductivity and the machining time. Simulating each new set of conditions in COMSOL is slow. This project
learns the mapping from inputs to profile from a set of COMSOL simulations, so new conditions can be
predicted almost instantly.

| Input | Meaning | Range in data |
|---|---|---|
| `V` | applied voltage | 30 – 50 |
| `k` | electrolyte conductivity | 10 – 25 |
| `t` | machining time (s) | 1 – 50 |

**Output:** the trench profile `y(x)`, sampled at 500 points.

## Data

- 550 COMSOL profiles: 11 (V, k) combinations × 50 time steps, 500 x-points each
- Columns: `V, k, t, x, y`; all runs use a 1 s simulation time step
- The data file is not included in this repository (see [`data/README.md`](data/README.md))

![Depth vs time](images/depth_vs_time.png)

## Method

1. **Split each profile into depth and shape.** Depth = `-min(y)`, modelled in log space;
   shape = `y / depth`, a normalized profile.
2. **Compress the shape with PCA** (8 modes), so the model predicts 8 numbers instead of 500.
3. **MLP ensemble** (3–5 networks, 2 hidden layers of 64, tanh) maps `(V, k, log t)` to
   `[log depth, PCA coefficients]`. Averaging several networks reduces variance.
4. **Reconstruct** the profile: inverse PCA → renormalize → multiply by depth.
5. **Baseline:** a per-time linear model (log depth and shape linear in V and k) that the MLP must beat.

## Validation: leave-one-combination-out (LOCO)

Each (V, k) combination is held out in turn. Both models are trained on the other 10 combinations and
predict the held-out combination's **entire time history**. This tests generalisation to process conditions
the model has never seen. Corner combinations (lowest/highest V or k) are extrapolation, which is harder.

### Results

Mean relative error over held-out combinations ("early" = t ≤ 10 s):

| Metric | MLP surrogate | Linear baseline |
|---|---|---|
| Whole-profile error, early | **1.30%** | 2.92% |
| Whole-profile error, late (t > 10 s) | **1.07%** | 1.66% |
| Depth error, early | **0.88%** | 2.59% |

- Best held-out case: **0.33%** whole-profile error (V = 35, k = 20, t > 10 s); interior combinations are
  mostly below 1%.
- Largest errors are at the corners of the data range (e.g. V = 30, k = 25), where the model extrapolates.
- For depth alone at long times (t > ~12 s), the linear baseline is slightly better; the MLP is better for the
  full profile at all times.

<details>
<summary>Per-combination results</summary>

| V | k | MLP early % | Linear early % | MLP late % | Linear late % | MLP depth early % | Linear depth early % |
|---|---|---|---|---|---|---|---|
| 30 | 10 | 2.46 | 3.85 | 0.98 | 2.72 | 1.93 | 3.69 |
| 30 | 25 | 2.27 | 5.98 | 3.54 | 3.12 | 1.81 | 5.65 |
| 35 | 10 | 1.38 | 1.63 | 0.43 | 1.00 | 0.86 | 1.09 |
| 35 | 20 | 0.98 | 2.74 | 0.33 | 1.49 | 0.77 | 2.39 |
| 40 | 10 | 1.11 | 1.04 | 0.36 | 0.39 | 0.68 | 0.57 |
| 40 | 15 | 0.90 | 3.71 | 1.47 | 1.59 | 0.65 | 3.46 |
| 40 | 20 | 0.67 | 3.19 | 0.51 | 1.27 | 0.40 | 2.79 |
| 40 | 25 | 0.66 | 1.43 | 1.00 | 1.11 | 0.33 | 1.17 |
| 45 | 10 | 0.97 | 1.45 | 0.34 | 0.82 | 0.55 | 1.27 |
| 45 | 25 | 1.09 | 3.24 | 1.35 | 2.87 | 0.51 | 3.09 |
| 50 | 10 | 1.81 | 3.82 | 1.42 | 1.91 | 1.16 | 3.33 |

</details>

![LOCO error vs time](images/loco_error_vs_time.png)

**Caveat:** 1 s time-step runs are about 4–9% deeper than finer-step runs at t = 3–6 s, so part of the
early-time error reflects the simulation, not only the model.

## How to run

```bash
pip install -r requirements.txt

# put the data file at data/ECM_VkT_merged_1s.xlsx, then:
python evaluate_loco.py                       # LOCO validation -> results/
python predict.py --V 37 --k 17 --t-max 50    # train on all data, predict new conditions -> results/
```

Or open [`notebooks/ECM_profile_prediction.ipynb`](notebooks/ECM_profile_prediction.ipynb)
(works locally or in Google Colab; set `DATA_PATH = None` in Colab to upload the file).

Keep new inputs inside the training ranges (V 30–50, k 10–25); outside them predictions are extrapolation.

## Repository structure

```
ecm_model.py        data loading, error metrics, LinearBaseline and ProfileModel (PCA + MLP ensemble)
evaluate_loco.py    leave-one-combination-out validation, summary tables and plots
predict.py          final model on all data + predictions for new (V, k, t)
notebooks/          original analysis notebook with outputs
images/             result figures used in this README
data/               place the COMSOL export here (not included)
```

## Tech stack

Python · scikit-learn (PCA, MLPRegressor) · NumPy · pandas · Matplotlib · COMSOL Multiphysics (data generation)

## Future work

- Add tool diameter, mesh element size and simulation step size as inputs
- More (V, k) combinations to reduce extrapolation error at the corners of the range

## Acknowledgements

B.Tech project at IIT Dharwad, guided by Prof. Vyom Sharma and Prof. Achyut Mani Tripathi.
