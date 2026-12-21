"""CEC 2022 single-objective bound-constrained suite, vectorized (numpy).

Faithful port of the organizers' C code (cec22_test_func.cpp, github.com/P-N-Suganthan/2022-SO-BO),
including its implementation details:
  * F3 and the last component of F7 (Schaffer F7) read the global buffer y, i.e. F3 uses the
    shifted but NOT rotated vector, and the F7 component uses the first n6 entries of the full
    shuffled vector instead of its own sub-vector.
  * F4: the "step" rounding in the C code acts on a buffer that is overwritten before use, so F4 is
    the shifted and rotated Rastrigin function.
  * cf_cal uses INF = 1e99 when a point coincides with a component optimum.
Validated against the compiled C code (see validate_cec2022.py).
Usage: p = CEC2022(func, D); f = p(X) with X of shape (n, D) or (D,).
"""
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cec2022_data')
BIAS = {1: 300., 2: 400., 3: 600., 4: 800., 5: 900., 6: 1800., 7: 2000., 8: 2200.,
        9: 2300., 10: 2400., 11: 2600., 12: 2700.}
INF = 1.0e99


def _tokens(path):
    with open(path) as fh:
        return fh.read().split()


# ---------------------------------------------------------------- basic functions (z already transformed)
def _ellips(z):
    n = z.shape[1]
    c = 10.0 ** (6.0 * np.arange(n) / (n - 1))
    return (c * z * z).sum(1)


def _bent_cigar(z):
    return z[:, 0] ** 2 + 1e6 * (z[:, 1:] ** 2).sum(1)


def _discus(z):
    return 1e6 * z[:, 0] ** 2 + (z[:, 1:] ** 2).sum(1)


def _rosenbrock(z):
    z = z + 1.0
    t1 = z[:, :-1] ** 2 - z[:, 1:]
    t2 = z[:, :-1] - 1.0
    return (100.0 * t1 * t1 + t2 * t2).sum(1)


def _ackley(z):
    n = z.shape[1]
    s1 = -0.2 * np.sqrt((z * z).sum(1) / n)
    s2 = np.cos(2.0 * np.pi * z).sum(1) / n
    return np.e - 20.0 * np.exp(s1) - np.exp(s2) + 20.0


def _griewank(z):
    n = z.shape[1]
    return 1.0 + (z * z).sum(1) / 4000.0 - np.prod(np.cos(z / np.sqrt(1.0 + np.arange(n))), axis=1)


def _rastrigin(z):
    return (z * z - 10.0 * np.cos(2.0 * np.pi * z) + 10.0).sum(1)


def _schwefel(z):
    n = z.shape[1]
    z = z + 4.209687462275036e+002
    f = np.zeros(z.shape[0])
    hi = z > 500
    lo = z < -500
    mid = ~(hi | lo)
    fm = np.fmod(z, 500.0)
    fa = np.fmod(np.abs(z), 500.0)
    t = np.where(hi, -(500.0 - fm) * np.sin(np.sqrt(np.abs(500.0 - fm))) + ((z - 500.0) / 100) ** 2 / n, 0.0)
    t += np.where(lo, -(-500.0 + fa) * np.sin(np.sqrt(np.abs(500.0 - fa))) + ((z + 500.0) / 100) ** 2 / n, 0.0)
    t += np.where(mid, -z * np.sin(np.sqrt(np.abs(z))), 0.0)
    f = t.sum(1)
    return f + 4.189828872724338e+002 * n


def _grie_rosen(z):
    z = z + 1.0
    zn = np.roll(z, -1, axis=1)          # z[i+1], with wrap-around for the last term
    t1 = z * z - zn
    t2 = z - 1.0
    temp = 100.0 * t1 * t1 + t2 * t2
    return (temp * temp / 4000.0 - np.cos(temp) + 1.0).sum(1)


def _escaffer6(z):
    zn = np.roll(z, -1, axis=1)
    s = z * z + zn * zn
    t1 = np.sin(np.sqrt(s)) ** 2
    t2 = 1.0 + 0.001 * s
    return (0.5 + (t1 - 0.5) / (t2 * t2)).sum(1)


def _happycat(z):
    n = z.shape[1]
    z = z - 1.0
    r2 = (z * z).sum(1)
    sz = z.sum(1)
    return np.abs(r2 - n) ** 0.25 + (0.5 * r2 + sz) / n + 0.5


def _hgbat(z):
    n = z.shape[1]
    z = z - 1.0
    r2 = (z * z).sum(1)
    sz = z.sum(1)
    return np.abs(r2 ** 2 - sz ** 2) ** 0.5 + (0.5 * r2 + sz) / n + 0.5


def _schaffer_f7(y, n):
    """Uses the first n entries of buffer y (C-code behaviour)."""
    zz = np.sqrt(y[:, :n - 1] ** 2 + y[:, 1:n] ** 2)
    tmp = np.sin(50.0 * zz ** 0.2)
    f = (np.sqrt(zz) + np.sqrt(zz) * tmp * tmp).sum(1)
    return f * f / (n - 1) / (n - 1)


def _levy(z):
    w = 1.0 + z / 4.0
    term1 = np.sin(np.pi * w[:, 0]) ** 2
    term3 = (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2)
    wi = w[:, :-1]
    s = ((wi - 1) ** 2 * (1 + 10 * np.sin(np.pi * wi + 1) ** 2)).sum(1)
    return term1 + s + term3


def _zakharov(z):
    n = z.shape[1]
    s1 = (z * z).sum(1)
    s2 = (0.5 * np.arange(1, n + 1) * z).sum(1)
    return s1 + s2 ** 2 + s2 ** 4


def _katsuura(z):
    n = z.shape[1]
    tmp3 = (1.0 * n) ** 1.2
    p2 = 2.0 ** np.arange(1, 33)
    t = z[:, :, None] * p2
    temp = (np.abs(t - np.floor(t + 0.5)) / p2).sum(2)
    f = np.prod((1.0 + np.arange(1, n + 1) * temp) ** (10.0 / tmp3), axis=1)
    c = 10.0 / n / n
    return f * c - c


# sh_rate of each basic function in sr_func
RATE = {'rosenbrock': 2.048 / 100.0, 'griewank': 6.0, 'rastrigin': 5.12 / 100.0, 'schwefel': 10.0,
        'grie_rosen': 5.0 / 100.0, 'happycat': 5.0 / 100.0, 'hgbat': 5.0 / 100.0, 'katsuura': 5.0 / 100.0}
FUN = {'ellips': _ellips, 'bent_cigar': _bent_cigar, 'discus': _discus, 'rosenbrock': _rosenbrock,
       'ackley': _ackley, 'griewank': _griewank, 'rastrigin': _rastrigin, 'schwefel': _schwefel,
       'grie_rosen': _grie_rosen, 'escaffer6': _escaffer6, 'happycat': _happycat, 'hgbat': _hgbat,
       'levy': _levy, 'zakharov': _zakharov, 'katsuura': _katsuura}

HYB = {6: (['bent_cigar', 'hgbat', 'rastrigin'], [0.4, 0.4, 0.2]),
       7: (['hgbat', 'katsuura', 'ackley', 'rastrigin', 'schwefel', 'schaffer_f7'], [0.1, 0.2, 0.2, 0.2, 0.1, 0.2]),
       8: (['katsuura', 'happycat', 'grie_rosen', 'schwefel', 'ackley'], [0.3, 0.2, 0.2, 0.1, 0.2])}
# (name, r_flag, scale applied after evaluation)
COMP = {9: ([('rosenbrock', 1, 10000 / 1e4), ('ellips', 1, 10000 / 1e10), ('bent_cigar', 1, 10000 / 1e30),
             ('discus', 1, 10000 / 1e10), ('ellips', 0, 10000 / 1e10)], [10, 20, 30, 40, 50], [0, 200, 300, 100, 400]),
        10: ([('schwefel', 0, 1.0), ('rastrigin', 1, 1.0), ('hgbat', 1, 1.0)], [20, 10, 10], [0, 200, 100]),
        11: ([('escaffer6', 1, 10000 / 2e7), ('schwefel', 1, 1.0), ('griewank', 1, 1000 / 100),
              ('rosenbrock', 1, 1.0), ('rastrigin', 1, 10000 / 1e3)], [20, 20, 30, 30, 20], [0, 200, 300, 400, 200]),
        12: ([('hgbat', 1, 10000 / 1000), ('rastrigin', 1, 10000 / 1e3), ('schwefel', 1, 10000 / 4e3),
              ('bent_cigar', 1, 10000 / 1e30), ('ellips', 1, 10000 / 1e10), ('escaffer6', 1, 10000 / 2e7)],
             [10, 20, 30, 40, 50, 60], [0, 300, 500, 100, 400, 200])}
SINGLE = {1: 'zakharov', 2: 'rosenbrock', 4: 'rastrigin', 5: 'levy'}


class CEC2022:
    lb, ub = -100.0, 100.0

    def __init__(self, func, D, data_dir=DATA):
        assert 1 <= func <= 12 and D in (10, 20)
        self.func, self.D, self.fopt = func, D, BIAS[func]
        mt = np.array(_tokens(os.path.join(data_dir, f'M_{func}_D{D}.txt')), dtype=float)
        if func < 9:
            self.M = mt[:D * D].reshape(D, D)
            sh = np.array(_tokens(os.path.join(data_dir, f'shift_data_{func}.txt')), dtype=float)
            self.O = sh[:D]
        else:
            k = len(COMP[func][0])
            self.M = mt[:k * D * D].reshape(k, D, D)
            with open(os.path.join(data_dir, f'shift_data_{func}.txt')) as fh:
                rows = [ln.split() for ln in fh if ln.strip()]
            self.O = np.array([[float(v) for v in rows[i][:D]] for i in range(k)])
        if 6 <= func <= 8:
            ss = np.array(_tokens(os.path.join(data_dir, f'shuffle_data_{func}_D{D}.txt')), dtype=int)
            self.S = ss[:D] - 1
            names, gp = HYB[func]
            g = [int(np.ceil(p * D)) for p in gp[:-1]]
            g.append(D - sum(g))
            self.G = np.cumsum([0] + g)

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        f = self.func
        if f in SINGLE:
            name = SINGLE[f]
            y = (X - self.O) * RATE.get(name, 1.0)
            return FUN[name](y @ self.M.T) + self.fopt
        if f == 3:
            y = X - self.O                     # Schaffer F7 reads y (not rotated)
            return _schaffer_f7(y, self.D) + self.fopt
        if f in HYB:
            z = (X - self.O) @ self.M.T
            y = z[:, self.S]
            names, _ = HYB[f]
            tot = np.zeros(X.shape[0])
            for i, name in enumerate(names):
                a, b = self.G[i], self.G[i + 1]
                if name == 'schaffer_f7':
                    tot += _schaffer_f7(y, b - a)  # C code reads y[0..n-1] of the full buffer
                else:
                    tot += FUN[name](y[:, a:b] * RATE.get(name, 1.0))
            return tot + self.fopt
        comps, delta, bias = COMP[f]
        n = self.D
        fit = np.empty((X.shape[0], len(comps)))
        w = np.empty_like(fit)
        for i, (name, rflag, sc) in enumerate(comps):
            y = (X - self.O[i]) * RATE.get(name, 1.0)
            z = y @ self.M[i].T if rflag else y
            fit[:, i] = FUN[name](z) * sc + bias[i]
            d2 = ((X - self.O[i]) ** 2).sum(1)
            with np.errstate(divide='ignore'):
                wi = np.where(d2 != 0, np.sqrt(1.0 / np.where(d2 != 0, d2, 1.0)) * np.exp(-d2 / 2.0 / n / delta[i] ** 2), INF)
            w[:, i] = wi
        wsum = w.sum(1)
        allzero = w.max(1) == 0
        w[allzero] = 1.0
        wsum[allzero] = len(comps)
        return (w / wsum[:, None] * fit).sum(1) + self.fopt
