"""Surrogate models for ECM anode (trench) profile prediction.

Each COMSOL profile y(x) is split into
  * depth  = -min(y), modelled in log space, and
  * shape  = y / depth, compressed with PCA.
An MLP ensemble maps (V, k, log t) to [log depth, PCA coefficients].
A per-time linear model in (V, k) is used as the baseline to beat.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor

# Default hyperparameters (same as the original notebook)
N_MODES = 8          # PCA modes for the normalized shape
HIDDEN = (64, 64)    # MLP hidden layers
N_ENSEMBLE = 3       # number of MLPs averaged (5 for the final model)
SEED = 0


# ---------------------------------------------------------------- data
def load_profiles(path):
    """Read the COMSOL export (columns V, k, t, x, y) into a dict.

    Returns
    -------
    profiles : dict mapping (V, k, t) -> y array (sorted by x)
    xs       : sorted array of x positions (same for every profile)
    """
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df = df[["V", "k", "t", "x", "y"]].sort_values(["V", "k", "t", "x"]).reset_index(drop=True)

    xs = np.sort(df.x.unique())
    profiles = {}
    for (V, k, t), g in df.groupby(["V", "k", "t"]):
        g = g.sort_values("x")
        assert len(g) == len(xs), f"profile {(V, k, t)} has {len(g)} points, expected {len(xs)}"
        profiles[(float(V), float(k), float(t))] = g.y.values
    return profiles, xs


def combos(profiles):
    """Sorted list of the (V, k) combinations present in the data."""
    return sorted({(v, k) for v, k, _ in profiles})


# ---------------------------------------------------------------- metrics
def rel_l2(pred, true):
    """Relative L2 error of the whole profile."""
    return np.linalg.norm(pred - true) / np.linalg.norm(true)


def rel_depth(pred, true):
    """Relative error of the maximum depth."""
    return abs(-pred.min() + true.min()) / abs(true.min())


def _split(profiles, keys):
    V = np.array([k[0] for k in keys])
    K = np.array([k[1] for k in keys])
    T = np.array([k[2] for k in keys])
    Y = np.array([profiles[k] for k in keys])
    d = -Y.min(axis=1)
    return V, K, T, Y, d


# ---------------------------------------------------------------- models
class LinearBaseline:
    """At each time step, log depth and normalized shape are linear in (V, k)."""

    def fit(self, profiles, keys):
        self.models = {}
        for t in sorted({k[2] for k in keys}):
            kk = [k for k in keys if k[2] == t]
            if len(kk) < 3:
                continue
            V, K, _, Y, d = _split(profiles, kk)
            A = np.c_[np.ones(len(kk)), V, K]
            B = np.c_[np.log(d), Y / d[:, None]]
            self.models[t] = np.linalg.lstsq(A, B, rcond=None)[0]
        return self

    def can_predict(self, T):
        return all(t in self.models for t in T)

    def predict(self, V, K, T):
        out = []
        for v, k, t in zip(V, K, T):
            b = np.array([1, v, k]) @ self.models[t]
            s = b[1:]
            s = s / (-s.min())
            out.append(np.exp(b[0]) * s)
        return np.array(out)


class ProfileModel:
    """PCA + MLP-ensemble surrogate: (V, k, log t) -> full profile y(x)."""

    def __init__(self, n_modes=N_MODES, hidden=HIDDEN, n_ens=N_ENSEMBLE, seed=SEED):
        self.n_modes, self.hidden, self.n_ens, self.seed = n_modes, hidden, n_ens, seed

    def _features(self, V, K, T):
        F = np.c_[np.asarray(V, float), np.asarray(K, float), np.log(np.asarray(T, float))]
        return (F - self.mu) / self.sd

    def fit(self, profiles, keys):
        V, K, T, Y, d = _split(profiles, keys)

        # input scaling
        F = np.c_[V, K, np.log(T)]
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9

        # normalized shape -> PCA coefficients
        S = Y / d[:, None]
        self.pca = PCA(self.n_modes).fit(S)
        C = self.pca.transform(S)
        self.cs = C[:, 0].std() + 1e-12

        # log depth, standardized
        ld = np.log(d)
        self.mD, self.sD = ld.mean(), ld.std() + 1e-9

        targets = np.c_[(ld - self.mD) / self.sD, C / self.cs]
        X = self._features(V, K, T)
        self.nets = [
            MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", solver="lbfgs",
                         alpha=1e-6, max_iter=4000, tol=1e-10,
                         random_state=self.seed + i).fit(X, targets)
            for i in range(self.n_ens)
        ]
        return self

    def predict(self, V, K, T):
        X = self._features(V, K, T)
        out = np.mean([m.predict(X) for m in self.nets], axis=0)
        d = np.exp(out[:, 0] * self.sD + self.mD)
        S = self.pca.inverse_transform(out[:, 1:] * self.cs)
        S = S / (-S.min(axis=1, keepdims=True))
        return d[:, None] * S
