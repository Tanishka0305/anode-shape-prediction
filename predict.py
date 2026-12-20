"""Train the final model on all data and predict profiles for new inputs.

Stay inside the training ranges (V 30-50, k 10-25); outside them the
prediction is extrapolation and is not reliable.

Usage:
    python predict.py --data data/ECM_VkT_merged_1s.xlsx --V 37 --k 17 --t-max 50
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecm_model import LinearBaseline, ProfileModel, load_profiles, rel_l2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ECM_VkT_merged_1s.xlsx")
    p.add_argument("--V", type=float, default=37.0, help="voltage")
    p.add_argument("--k", type=float, default=17.0, help="electrolyte conductivity")
    p.add_argument("--t-max", type=float, default=50.0, help="predict t = 1, 2, ..., t-max seconds")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    profiles, xs = load_profiles(args.data)
    keys = list(profiles.keys())

    final = ProfileModel(n_ens=5).fit(profiles, keys)
    lin = LinearBaseline().fit(profiles, keys)

    T = np.arange(1, args.t_max + 1, 1.0)
    V, K = np.full(len(T), args.V), np.full(len(T), args.k)
    P = final.predict(V, K, T)

    if lin.can_predict(T):
        Pl = lin.predict(V, K, T)
        idx = [i for i in (0, 2, 5, 9, len(T) - 1) if i < len(T)]
        print("MLP vs linear baseline, whole-profile difference (%) at t =",
              [float(T[i]) for i in idx], ":", [round(float(100 * rel_l2(P[i], Pl[i])), 2) for i in idx])

    out = pd.DataFrame({"V": args.V, "k": args.k,
                        "t": np.repeat(T, len(xs)), "x": np.tile(xs, len(T)), "y": P.ravel()})
    csv_path = os.path.join(args.out, f"predicted_profiles_V{args.V:g}_k{args.k:g}.csv")
    out.to_csv(csv_path, index=False)
    print(out.shape, "saved to", csv_path)

    fig, ax = plt.subplots(figsize=(7, 4))
    for t in [t for t in (1, 3, 10, 20, 50) if t <= args.t_max]:
        ax.plot(xs, P[int(t) - 1], label=f"t = {t:g} s")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Predicted anode profile, V = {args.V:g}, k = {args.k:g}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, f"predicted_profiles_V{args.V:g}_k{args.k:g}.png"), dpi=150)


if __name__ == "__main__":
    main()
