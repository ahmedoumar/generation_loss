"""Linear geometry of the count code.

States X and labels Z = [t, k] are residualized for target colour (Frisch-Waugh) before every measurement.
Estimators are validated against planted geometries in tests/test_geometry.py.
"""
import numpy as np
from sklearn.covariance import LedoitWolf

N_PC = 64
COLOURS = ("red", "blue", "black")


def residualizer(colour):
    """Projector removing intercept + target-colour means (Frisch-Waugh)."""
    C = np.stack([colour == c for c in COLOURS], 1).astype(float)
    return lambda A: A - C @ np.linalg.lstsq(C, A, rcond=None)[0]


def zscore(X, ref=None):
    ref = X if ref is None else ref
    mu, sd = ref.mean(0), ref.std(0)
    sd[sd < 1e-8] = np.inf
    return (X - mu) / sd


def betas(X, Z):
    """OLS coefficients of residualized states on residualized [t, k] (2 x D)."""
    return np.linalg.solve(Z.T @ Z, Z.T @ X)


def crossfit(X, Z, half):
    """Cross-fitted S, cosine and squared norms from two disjoint halves."""
    A, B = betas(X[half], Z[half]), betas(X[~half], Z[~half])
    tt = A[0] @ B[0]
    kk = A[1] @ B[1]
    tk = 0.5 * (A[0] @ B[1] + A[1] @ B[0])
    S = tk / tt if tt > 0 else np.nan
    cos = tk / np.sqrt(tt * kk) if tt > 0 and kk > 0 else np.nan
    return S, cos, tt, kk


def ratio(y, Z):
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    return b[1] / b[0], b[0], b[1]


def shape(X, t, rng):
    """Split-half centroid geometry of the target curve (X already residualized and z-scored)."""
    levels = np.unique(t)
    ca, cb = [], []
    for v in levels:
        idx = rng.permutation(np.flatnonzero(t == v))
        h = len(idx) // 2
        ca.append(X[idx[:h]].mean(0))
        cb.append(X[idx[h:]].mean(0))
    ca, cb = np.array(ca), np.array(cb)
    ca -= ca.mean(0)
    cb -= cb.mean(0)
    G = 0.5 * (ca @ cb.T + cb @ ca.T)
    w, V = np.linalg.eigh(G)
    w, V = w[::-1], V[:, ::-1]
    pos = np.clip(w, 0, None)
    coord = V[:, 0] * np.sign(np.corrcoef(V[:, 0], levels)[0, 1])
    return dict(frac_1d=pos[0] / pos.sum(), frac_2d=pos[:2].sum() / pos.sum(),
                rho_lin=np.corrcoef(coord, levels)[0, 1], rho_log=np.corrcoef(coord, np.log(levels))[0, 1])


def whiten(X, Z):
    """Top-PC projection whitened by the Ledoit-Wolf residual covariance after removing the count effects."""
    U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    P = X @ Vt[:N_PC].T
    R = P - Z @ betas(P, Z)
    C = LedoitWolf().fit(R).covariance_
    w, V = np.linalg.eigh(C)
    return P @ V @ np.diag(w ** -0.5) @ V.T


def bin_index(values, bins):
    out = np.full(len(values), -1)
    for j, (lo, hi) in enumerate(bins):
        out[(values >= lo) & (values <= hi)] = j
    return out


def crossnobis(Xw, cond, levels, groups):
    """Unbiased squared distances between condition means from two disjoint image groups (upper triangle)."""
    A = np.array([Xw[groups[0] & (cond == c)].mean(0) for c in levels])
    B = np.array([Xw[groups[1] & (cond == c)].mean(0) for c in levels])
    iu = np.triu_indices(len(levels), 1)
    return ((A[:, None] - A) * (B[:, None] - B)).sum(-1)[iu]


def rsa(Xw, t, k, t_bins, k_bins, rng, n_split=10):
    """Axis-free geometry from crossnobis distances between 5 x 5 (t, k) bins.

    In a linear code, d^2(i, j) = a dt^2 + b dk^2 + 2c dt dk with a = |b_t|^2, b = |b_k|^2, c = b_t . b_k, so a
    no-intercept regression of squared distances on [dt^2, dk^2, 2 dt dk] gives S_rsa = c / a and cos_rsa without
    fitting any axis. r2_linear is how much of the distance structure that linear-code model explains;
    r2_total / r2_target fit a single collinear total-count or target-only model (free scale) for comparison.
    Reliability: correlation of distance vectors from two disjoint quarters-pairs of the images (split-half).
    """
    tb, kb = bin_index(t, t_bins), bin_index(k, k_bins)
    cond = tb * len(k_bins) + kb
    levels = np.unique(cond)
    tc = np.array([np.mean(t[cond == c]) for c in levels])
    kc = np.array([np.mean(k[cond == c]) for c in levels])
    iu = np.triu_indices(len(levels), 1)
    dt, dk = (tc[:, None] - tc)[iu], (kc[:, None] - kc)[iu]
    Ds, rel = [], []
    for _ in range(n_split):
        q = np.empty(len(t), int)  # quarters balanced within each bin, so no bin is ever empty
        for c in levels:
            idx = rng.permutation(np.flatnonzero(cond == c))
            q[idx] = np.arange(len(idx)) % 4
        Ds.append(crossnobis(Xw, cond, levels, (q < 2, q >= 2)))
        rel.append(np.corrcoef(crossnobis(Xw, cond, levels, (q == 0, q == 1)),
                               crossnobis(Xw, cond, levels, (q == 2, q == 3)))[0, 1])
    d = np.mean(Ds, 0)
    F = np.c_[dt ** 2, dk ** 2, 2 * dt * dk]
    (a, b, c), *_ = np.linalg.lstsq(F, d, rcond=None)
    ss = np.sum((d - d.mean()) ** 2)
    r2 = lambda f: 1 - np.sum((d - f) ** 2) / ss  # noqa: E731
    fit1 = lambda x: x * (x @ d) / (x @ x)  # noqa: E731
    return dict(S_rsa=c / a, cos_rsa=c / np.sqrt(a * b) if a > 0 and b > 0 else np.nan, r2_linear=r2(F @ [a, b, c]),
                r2_total=r2(fit1((dt + dk) ** 2)), r2_target=r2(fit1(dt ** 2)), rsa_reliability=float(np.mean(rel)))


# Cross-fitted target/distractor plane (analyze_lattice.py)

def plane(X, Z):
    B = betas(X, Z)
    e1 = B[0] / np.linalg.norm(B[0])
    e2 = B[1] - (B[1] @ e1) * e1
    return np.c_[e1, e2 / np.linalg.norm(e2)], np.linalg.norm(B[0]), B


def centroids(X, cell, idx, n_cells=25):
    C = np.full((n_cells, X.shape[1]), np.nan)
    for c in range(len(C)):
        m = idx[cell[idx] == c]
        if len(m):
            C[c] = X[m].mean(0)
    return C


def quarters(cell, idx, rng):
    """Bin-balanced split of the index set idx into two halves."""
    q = np.zeros(len(cell), bool)
    for c in np.unique(cell[idx]):
        m = rng.permutation(idx[cell[idx] == c])
        q[m[::2]] = True
    return idx[q[idx]], idx[~q[idx]]


def ve(P, C1, C2):
    ok = ~np.isnan(C1).any(1) & ~np.isnan(C2).any(1)
    C1, C2 = C1[ok] - C1[ok].mean(0), C2[ok] - C2[ok].mean(0)
    return np.sum((C1 @ P) * (C2 @ P)) / np.sum(C1 * C2)


def angle(u, v):
    return np.degrees(np.arccos(np.clip(abs(u @ v) / np.linalg.norm(u) / np.linalg.norm(v), 0, 1)))
