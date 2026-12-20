"""Leave-one-combination-out (LOCO) validation.

Each (V, k) combination is held out in turn; the MLP surrogate and the
per-time linear baseline are trained on the remaining combinations and
predict the held-out combination's whole time history.

Usage:
    python evaluate_loco.py --data data/ECM_VkT_merged_1s.xlsx
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

from ecm_model import (LinearBaseline, ProfileModel, combos, load_profiles,
                       rel_depth, rel_l2)


def run_loco(profiles):
    rows = []
    for hv, hk in combos(profiles):
        keys = [key for key in profiles if (key[0], key[1]) != (hv, hk)]
        tt = sorted(t for (v, k, t) in profiles if (v, k) == (hv, hk))
        mlp = ProfileModel().fit(profiles, keys)
        lin = LinearBaseline().fit(profiles, keys)

        V, K, T = np.full(len(tt), hv), np.full(len(tt), hk), np.array(tt)
        Pm = mlp.predict(V, K, T)
        Pl = lin.predict(V, K, T) if lin.can_predict(tt) else None

        for i, t in enumerate(tt):
            true = profiles[(hv, hk, t)]
            rec = dict(V=hv, k=hk, t=t,
                       mlp_l2=rel_l2(Pm[i], true), mlp_depth=rel_depth(Pm[i], true))
            if Pl is not None:
                rec.update(lin_l2=rel_l2(Pl[i], true), lin_depth=rel_depth(Pl[i], true))
            rows.append(rec)
        print(f"held out V={hv:g}, k={hk:g}: done")
    return pd.DataFrame(rows)


def summarize(res, early_t):
    def summ(r):
        e = r.t <= early_t
        return pd.Series({
            "MLP early %": 100 * r[e].mlp_l2.mean(),
            "linear early %": 100 * r[e].lin_l2.mean(),
            "MLP late %": 100 * r[~e].mlp_l2.mean(),
            "linear late %": 100 * r[~e].lin_l2.mean(),
            "MLP depth early %": 100 * r[e].mlp_depth.mean(),
            "linear depth early %": 100 * r[e].lin_depth.mean(),
        })
    table = res.groupby(["V", "k"]).apply(summ).round(2)
    overall = pd.Series({
        "MLP whole-profile error, mean %": 100 * res.mlp_l2.mean(),
        "Linear whole-profile error, mean %": 100 * res.lin_l2.mean(),
        "MLP depth error, mean %": 100 * res.mlp_depth.mean(),
        "Linear depth error, mean %": 100 * res.lin_depth.mean(),
    }).round(2)
    return table, overall


def plot_errors(res, early_t, path):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), sharex=True)
    for name, c, label in (("mlp", "tab:red", "MLP"), ("lin", "tab:blue", "per-time linear")):
        m = res.groupby("t")[[f"{name}_l2", f"{name}_depth"]].mean()
        ax[0].loglog(m.index, 100 * m[f"{name}_l2"], color=c, label=label)
        ax[1].loglog(m.index, 100 * m[f"{name}_depth"], color=c)
    ax[0].set_title("Mean whole-profile error on held-out combinations (%)")
    ax[1].set_title("Mean depth error (%)")
    for a in ax:
        a.axvline(early_t, color="k", ls=":")
        a.set_xlabel("t (s)")
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ECM_VkT_merged_1s.xlsx")
    p.add_argument("--early-t", type=float, default=10.0, help="'early' means t <= this (s)")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    profiles, xs = load_profiles(args.data)
    print(f"{len(profiles)} profiles | {len(xs)} x-points | {len(combos(profiles))} (V,k) combinations")

    res = run_loco(profiles)
    res.to_csv(os.path.join(args.out, "loco_errors.csv"), index=False)

    table, overall = summarize(res, args.early_t)
    print(f"\nWhole-profile and depth error per held-out combination (early = t <= {args.early_t:g} s)")
    print(table)
    print("\nOverall (all held-out combinations and times)")
    print(overall.to_string())
    table.to_csv(os.path.join(args.out, "loco_summary.csv"))

    plot_errors(res, args.early_t, os.path.join(args.out, "loco_error_vs_time.png"))
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
