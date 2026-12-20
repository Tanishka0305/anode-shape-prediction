# Data

Place the COMSOL export here as `ECM_VkT_merged_1s.xlsx` (a `.csv` with the same columns also works).

Expected columns:

| Column | Meaning |
|---|---|
| `V` | applied voltage |
| `k` | electrolyte conductivity |
| `t` | machining time (s) |
| `x` | position along the workpiece |
| `y` | profile height at `x` (negative = machined depth) |

Every `(V, k, t)` profile must have the same 500 `x` points.

The dataset is not included in this repository.
