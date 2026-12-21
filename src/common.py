"""Common pieces for the G2 experiment (survey): budget-controlled evaluator and HO operators.

The HO operators are copied from the verified port of HO.m (../exp/src/ho.py, checked line by line
against the authors' MATLAB code); test_engine.py checks that run_ho_engine without hooks reproduces
that port exactly for the same seed.
"""
import math
import numpy as np


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Counts function evaluations, stops exactly at max_nfe, and records the best feasible value.

    Points outside [lb, ub] are evaluated (some algorithms, e.g. HO's male update, do this) and
    counted, but only points inside the box can become the reported best solution.
    """

    def __init__(self, fun, lb, ub, max_nfe, checkpoints=()):
        self.fun, self.lb, self.ub, self.max_nfe = fun, lb, ub, int(max_nfe)
        self.nfe = 0
        self.best = np.inf
        self.xbest = None
        self.cps = sorted(int(c) for c in checkpoints)
        self.conv = []
        self.n_infeasible = 0

    def __call__(self, X):
        X = np.atleast_2d(X)
        rem = self.max_nfe - self.nfe
        if rem <= 0:
            raise BudgetExhausted
        Xe = X[:rem]
        fe = self.fun(Xe)
        feas = np.all((Xe >= self.lb) & (Xe <= self.ub), axis=1)
        self.n_infeasible += int((~feas).sum())
        # walk through the batch so the convergence record is exact at each checkpoint
        start = self.nfe
        fb = np.where(feas, fe, np.inf)
        run_min = np.minimum.accumulate(fb)
        while self.cps and len(self.conv) < len(self.cps) and self.cps[len(self.conv)] <= start + len(Xe):
            k = self.cps[len(self.conv)] - start - 1
            self.conv.append(min(self.best, run_min[k]) if k >= 0 else self.best)
        j = int(np.argmin(fb))
        if fb[j] < self.best:
            self.best = float(fb[j]); self.xbest = Xe[j].copy()
        self.nfe += len(Xe)
        if len(Xe) < len(X):
            out = np.full(len(X), np.inf)
            out[:len(Xe)] = fe
            return out
        return fe

    @property
    def done(self):
        return self.nfe >= self.max_nfe


def levy(n, m, beta, rng):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = rng.normal(0.0, sigma, (n, m))
    v = rng.normal(0.0, 1.0, (n, m))
    return u / np.abs(v) ** (1 / beta)


def ho_phase1(f, X, fit, i_list, dom, t, T, lb, ub, rng, ml=None, after_each=None):
    """HO Phase 1 for the individuals in i_list (sequential, as in HO.m).
    ml: optional callable(i) -> vector subtracted from the female candidate (MSHO)."""
    N, dim = X.shape
    tau = math.exp(-t / T)
    for i in i_list:
        I1 = rng.integers(1, 3); I2 = rng.integers(1, 3)
        Ip1 = rng.integers(0, 2, 2)
        k = rng.integers(1, N + 1)
        grp = rng.choice(N, k, replace=False)
        MG = X[grp].mean(axis=0)
        alfa = (I2 * rng.random(dim) + (1 - Ip1[0]),
                2 * rng.random(dim) - 1,
                rng.random(dim),
                I1 * rng.random(dim) + (1 - Ip1[1]),
                rng.random())
        A = alfa[rng.integers(5)]; B = alfa[rng.integers(5)]
        xi = X[i].copy()
        xp1 = xi + rng.random() * (dom - I1 * xi)
        if tau > 0.6:
            xp2 = xi + A * (dom - I2 * MG)
            if ml is not None:
                xp2 = xp2 - ml(i)
        else:
            if rng.random() > 0.5:
                xp2 = xi + B * (MG - dom)
                if ml is not None:
                    xp2 = xp2 - ml(i)
            else:
                xp2 = lb + rng.random() * (ub - lb)
        xp2 = np.clip(xp2, lb, ub)          # X_P1 is not clipped in HO.m
        fp = f(np.vstack([xp1, xp2]))
        if fp[0] < fit[i]:
            X[i] = xp1; fit[i] = fp[0]
        if fp[1] < fit[i]:
            X[i] = xp2; fit[i] = fp[1]
        if after_each is not None:
            after_each(i)


def ho_phase2(f, X, fit, idx, lb, ub, t, T, rng, predator=None, strong=None):
    """HO Phase 2 for the individuals in idx (vectorized; equivalent to the loop of HO.m).
    predator: optional callable(n2) -> predator positions (IHOA); strong: optional factor (MSHO)."""
    n2 = len(idx); dim = X.shape[1]
    if n2 == 0:
        return
    pred = predator(n2) if predator is not None else lb + rng.random((n2, dim)) * (ub - lb)
    fpred = f(pred)
    dist = np.abs(pred - X[idx])
    b = rng.uniform(2, 4, (n2, 1)); c = rng.uniform(1, 1.5, (n2, 1))
    d = rng.uniform(2, 3, (n2, 1)); l = rng.uniform(-2 * math.pi, 2 * math.pi, (n2, 1))
    RL = 0.05 * levy(n2, dim, 1.5, rng)
    eta = b / (c - d * np.cos(l))
    if strong is not None:
        eta = eta * strong
    better = (fit[idx] > fpred)[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):  # dist = 0 gives inf -> clipped (as in HO.m)
        xp3 = np.where(better, RL * pred + eta / dist, RL * pred + eta / (2 * dist + rng.random((n2, dim))))
    xp3 = np.nan_to_num(xp3, nan=0.0, posinf=np.inf, neginf=-np.inf)
    xp3 = np.clip(xp3, lb, ub)
    f3 = f(xp3)
    acc = f3 < fit[idx]
    X[idx[acc]] = xp3[acc]; fit[idx[acc]] = f3[acc]


def ho_phase3_candidates(X, lb, ub, t, rng, idx=None):
    n = len(X) if idx is None else len(idx)
    dim = X.shape[1]
    Xs = X if idx is None else X[idx]
    lo = lb / t; hi = ub / t
    sc = rng.integers(3, size=n)
    s = np.empty((n, dim))
    s[sc == 0] = 2 * rng.random(((sc == 0).sum(), dim)) - 1
    s[sc == 1] = rng.random(((sc == 1).sum(), 1))
    s[sc == 2] = rng.standard_normal(((sc == 2).sum(), 1))
    r10 = rng.random((n, 1))
    return np.clip(Xs + r10 * (lo + s * (hi - lo)), lb, ub)


def ho_phase3(f, X, fit, lb, ub, t, rng, idx=None):
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    xp4 = ho_phase3_candidates(X, lb, ub, t, rng, idx)
    f4 = f(xp4)
    acc = f4 < fit[idx]
    X[idx[acc]] = xp4[acc]; fit[idx[acc]] = f4[acc]


def greedy(f, X, fit, cand, idx=None):
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    fc = f(cand)
    acc = fc < fit[idx]
    X[idx[acc]] = cand[acc]; fit[idx[acc]] = fc[acc]
