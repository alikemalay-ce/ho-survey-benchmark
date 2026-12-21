"""Algorithms of the G2 experiment. Each function has the signature
    alg(ev, lb, ub, dim, max_nfe, rng) and runs until its schedule ends or ev raises BudgetExhausted.
Implementation cards (sources, equations, assumptions): 
"""
import math
import numpy as np
from common import ho_phase1, ho_phase2, ho_phase3, greedy, ho_phase3_candidates


# ----------------------------------------------------------------------------- HO engine
def run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=30, init=None, predator=None, extra=(), extra_fe=0,
                  ml=None, strong=None, phase3=None, after_p1=None, after_p2=None):
    """Original HO (HO.m) with optional hooks used by the variants.
    init(ev, N) -> (X, fit, nfe_used); predator(t, T, Xbest) -> callable(n2); extra: list of
    callables(ev, X, fit, Xbest, t, T) applied after Phase 3; extra_fe: their evaluations per iteration."""
    h = N // 2
    if init is None:
        X = lb + rng.random((N, dim)) * (ub - lb)
        fit = ev(X); n0 = N
    else:
        X, fit, n0 = init(ev, N)
    T = max(1, (max_nfe - n0) // (3 * N + extra_fe))
    ib = int(np.argmin(fit)); fbest = fit[ib]; Xbest = X[ib].copy()
    for t in range(1, T + 1):
        ib = int(np.argmin(fit))
        if fit[ib] < fbest:
            fbest = fit[ib]; Xbest = X[ib].copy()
        ho_phase1(ev, X, fit, range(h), Xbest, t, T, lb, ub, rng,
                  ml=(None if ml is None else (lambda i: ml(i, t, T))),
                  after_each=(None if after_p1 is None else (lambda i: after_p1(ev, X, fit, [i]))))
        pr = None if predator is None else predator(t, T, Xbest)
        ho_phase2(ev, X, fit, np.arange(h, N), lb, ub, t, T, rng, predator=pr,
                  strong=(None if strong is None else strong(t, T)))
        if after_p2 is not None:
            after_p2(ev, X, fit, np.arange(h, N))
        if phase3 is None:
            ho_phase3(ev, X, fit, lb, ub, t, rng)
        else:
            phase3(ev, X, fit, t, T)
        for fx in extra:
            fx(ev, X, fit, Xbest, t, T)
    return X, fit


def ho(ev, lb, ub, dim, max_nfe, rng):
    """Original HO, N = 30 (setting of the original study)."""
    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=30)


# ----------------------------------------------------------------------------- EBOHO (chen_solution_2025)
def eboho(ev, lb, ub, dim, max_nfe, rng, N=100):
    def init(ev, N):
        X = lb + (ub - lb) * rng.beta(0.8, 0.8, (N, dim))     # Eq. (21), element-wise
        return X, ev(X), N

    def elite_mean(ev, X, fit, Xbest, t, T):                  # Eqs. (22)-(24); r14 scalar per individual (assumption)
        elm = 0.7 * X[int(np.argmin(fit))] + 0.3 * X.mean(axis=0)   # population best = global best (greedy)
        r14 = rng.random((len(X), 1))
        cand = np.clip(X + r14 * (elm - X), lb, ub)
        greedy(ev, X, fit, cand)

    def lens(ev, X, fit, Xbest, t, T):                        # Eqs. (25)-(27); lambda per individual
        lam = 1 + rng.random((len(X), 1)) * (1 - t / T)
        c = (ub + lb) / 2
        cand = np.clip(c + c / lam - X / lam, lb, ub)
        greedy(ev, X, fit, cand)

    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, init=init, extra=(elite_mean, lens), extra_fe=2 * N)


# ----------------------------------------------------------------------------- IHOA (xiao_intelligent_2027)
def ihoa(ev, lb, ub, dim, max_nfe, rng, N=30):
    def init(ev, N):                                          # Eqs. (4)-(5): random + opposite, best N of 2N
        X = lb + rng.random((N, dim)) * (ub - lb)
        Xo = lb + ub - X
        A = np.vstack([X, Xo]); fa = ev(A)
        o = np.argsort(fa)[:N]
        return A[o].copy(), fa[o].copy(), 2 * N

    def predator(t, T, Xbest):                                # Eq. (6)
        return lambda n2: (1 - t / T) * (lb + rng.random((n2, dim)) * (ub - lb)) + (t / T) * Xbest

    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, init=init, predator=predator)


# ----------------------------------------------------------------------------- FHO (zhang_multi_2026)
def fho(ev, lb, ub, dim, max_nfe, rng, N=40, beta=2.0, cmin=0.15, w1=0.3, w2=0.1, S0=0.3, F=0.5,
        delta=0.3, p0=0.4, p1=0.4, pmin=0.1, sig=0.001):
    X = lb + rng.random((N, dim)) * (ub - lb)
    fit = ev(X)
    T = max(1, (max_nfe - N) // int(2.5 * N + 1))             # Eq. (15)
    ib = int(np.argmin(fit)); xs, fs = X[ib].copy(), fit[ib]

    def peers(i, k):                                          # distinct peers, i excluded (assumption)
        pool = np.delete(np.arange(N), i)
        return rng.choice(pool, k, replace=False)

    for t in range(1, T + 1):
        ratio = t / T
        order = np.argsort(fit, kind='stable')
        X, fit = X[order], fit[order]
        r = np.arange(1, N + 1)                               # ranks after sorting (1 = best)
        # FCDL on the bottom half
        for i in range(math.ceil(N / 2), N):
            a, b = peers(i, 2)
            ref = a if fit[a] <= fit[b] else b
            ci = math.tanh(beta * (r[i] - r[ref]) / N)
            ct = math.copysign(max(abs(ci), cmin), ci)
            y = X[i] + ct * rng.random(dim) * (X[ref] - X[i]) + w1 * ratio * rng.random() * (xs - X[i])
            y = np.clip(y, lb, ub); fy = ev(y)[0]
            if fy < fit[i]:
                X[i], fit[i] = y, fy
        # FRDS on all
        for i in range(N):
            a, b = peers(i, 2)
            bb, ww = (a, b) if fit[a] <= fit[b] else (b, a)
            g = abs(r[ww] - r[bb]) / N
            s = (S0 + F * g) * (1 - delta * ratio)
            y = X[i] + s * rng.random(dim) * (X[bb] - X[ww]) + w2 * rng.random() * (xs - X[i])
            y = np.clip(y, lb, ub); fy = ev(y)[0]
            if fy < fit[i]:
                X[i], fit[i] = y, fy
        # FRGM on all
        div = X.std(axis=0) / (ub - lb)
        for i in range(N):
            s3 = peers(i, 3)
            s3 = s3[np.argsort(fit[s3], kind='stable')]
            V = (2 * X[s3[0]] + X[s3[1]]) / 3 + (S0 + F * r[i] / N) * (1 - delta * ratio) * (X[s3[0]] - X[s3[2]])
            pj = np.maximum((1 - div) * (p0 + p1 * r[i] / N), pmin)
            m = rng.random(dim) < pj
            if not m.any():
                m[rng.integers(dim)] = True
            y = X[i].copy(); y[m] = V[m]
            y = np.clip(y, lb, ub); fy = ev(y)[0]
            if fy < fit[i]:
                X[i], fit[i] = y, fy
        # elite preservation
        ib = int(np.argmin(fit))
        if fit[ib] < fs:
            xs, fs = X[ib].copy(), fit[ib]
        iw = int(np.argmax(fit))
        y = np.clip(xs + sig * rng.standard_normal(dim) * (ub - lb), lb, ub); fy = ev(y)[0]
        if fy < fit[iw]:
            X[iw], fit[iw] = y, fy


def replace(f, X, fit, cand, idx):
    """Unconditional replacement (no greedy selection); used only in the MEHO_NG sensitivity run."""
    idx = np.asarray(idx)
    X[idx] = cand; fit[idx] = f(cand)


# ----------------------------------------------------------------------------- MEHO (jian_reinforcement_2026)
def meho(ev, lb, ub, dim, max_nfe, rng, N=30, b=1.0, greedy_evo=True, woa_standard=False):
    """Assumptions (not given in the paper): standard WOA coefficients (a: 2 -> 0 linearly,
    A1 = 2a r - a, C = 2r, vectors); greedy acceptance for every candidate."""
    X = lb + rng.random((N, dim)) * (ub - lb)
    fit = ev(X)
    k = N // 3
    fe_two = (2 * k + (N - 2 * k) + 2 * k + N) + (N + N)      # odd + even iteration
    T = max(1, 2 * (max_nfe - N) // fe_two)
    ib = int(np.argmin(fit)); xs = X[ib].copy(); fs = fit[ib]
    for t in range(1, T + 1):
        order = np.argsort(fit, kind='stable')
        k = N // 3
        dev, expl = order[:k], order[N - k:]
        mod = order[k:N - k]
        if fit[order[0]] < fs:
            xs, fs = X[order[0]].copy(), fit[order[0]]
        if t % 2 == 1:                                        # population update
            ho_phase1(ev, X, fit, dev, xs, t, T, lb, ub, rng)
            a = 2 - 2 * t / T
            cand = np.empty((len(mod), dim))
            for j, i in enumerate(mod):
                if woa_standard:                              # sensitivity run MEHO_WOA: original WOA (scalar A, C;
                    p = rng.random(); A1 = 2 * a * rng.random() - a; C = 2 * rng.random()   # |A| < 1 rule;
                    l = rng.uniform(-1, 1)                    # spiral distance |X* - X|), as in the other implementation
                    if p < 0.5:
                        ref = xs if abs(A1) < 1 else X[rng.integers(N)]
                        cand[j] = ref - A1 * np.abs(C * ref - X[i])
                    else:
                        cand[j] = np.abs(xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + xs
                    continue
                A1 = 2 * a * rng.random(dim) - a; C = 2 * rng.random(dim)
                p1, p2 = rng.random(), rng.random()
                if p2 < 0.5:
                    if p1 < 0.5:
                        cand[j] = xs - A1 * np.abs(C * xs - X[i])
                    else:
                        l = rng.uniform(-1, 1)
                        cand[j] = np.abs(C * xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + xs
                else:
                    xr = X[rng.integers(N)]
                    cand[j] = xr - A1 * np.abs(C * xr - X[i])
            greedy(ev, X, fit, np.clip(cand, lb, ub), mod)
            ho_phase2(ev, X, fit, np.asarray(expl), lb, ub, t, T, rng)
        else:                                                 # population evolution, Eqs. (55)-(60)
            evo = greedy if greedy_evo else replace          # sensitivity run MEHO_NG: no greedy in Eqs. (56), (60)
            evo(ev, X, fit, np.clip(X[dev] * (2 * rng.random((len(dev), 1))), lb, ub), dev)
            greedy(ev, X, fit, np.clip(lb + ub - X[mod], lb, ub), mod)          # Eq. (58) states greedy selection
            evo(ev, X, fit, np.clip(X[expl] * (rng.random((len(expl), 1)) + 1), lb, ub), expl)
        ho_phase3(ev, X, fit, lb, ub, t, rng)                 # Eq. (48), all individuals


# ----------------------------------------------------------------------------- IHO of li_efficient_2026
def iho_li(ev, lb, ub, dim, max_nfe, rng, N=30):
    """Port of IHO.m (github.com/lidaoyin/IHO-algorithm, commit 1623811). Same operator order and
    random-number roles; per-iteration evaluations vary, so T is set from the expected cost."""
    X = lb + rng.random((N, dim)) * (ub - lb)
    fit = ev(X)
    n3, n6 = int(math.floor(0.3 * N)), int(math.floor(0.6 * N))
    exp_fe = n3 + 1.5 * (n6 - n3) + 2 * (N - n6)
    T = max(1, int((max_nfe - N) // exp_fe))
    ib = int(np.argmin(fit)); fbest, Xbest = fit[ib], X[ib].copy()
    for t in range(1, T + 1):
        ib = int(np.argmin(fit))
        if fit[ib] < fbest:
            fbest, Xbest = fit[ib], X[ib].copy()
        o = np.argsort(fit, kind='stable'); Xs, fs = X[o].copy(), fit[o].copy()
        for i in range(n3):                                   # escape (HO Phase 3) for the best 30 %
            lo, hi = lb / t, ub / t
            ch = rng.integers(3)
            Dv = (2 * rng.random(dim) - 1) if ch == 0 else (rng.random() if ch == 1 else rng.standard_normal())
            xp = np.clip(Xs[i] + rng.random() * (lo + Dv * (hi - lo)), lb, ub)
            fp = ev(xp)[0]
            if fp < fs[i]:
                Xs[i], fs[i] = xp, fp
        j = int(np.argmin(fs)); Xbest = Xs[j].copy()
        for i in range(n3, n6):                               # defence
            R1 = 0.15 * (rng.random() + 1); R2 = 0.4 * rng.integers(1, 3)
            D1 = rng.integers(1, 3)
            DP = (R1 if D1 == 1 else R2) * (2 * rng.random(dim) - 1)
            pred = np.clip(Xs[i] + DP * (ub - lb), lb, ub)
            fpred = ev(pred)[0]
            if fs[i] > fpred:
                fs[i], Xs[i] = fpred, pred
            else:
                if D1 == 1:
                    xn = Xs[i] + rng.random() * (Xbest - np.abs(Xs[i])) - rng.random() * (pred - np.abs(Xs[i]))
                else:
                    xn = Xs[i] - rng.random(dim) * (pred - Xs[i])
                xn = np.clip(xn, lb, ub); fn = ev(xn)[0]
                if fn < fs[i]:
                    fs[i], Xs[i] = fn, xn
        j = int(np.argmin(fs)); Xbest = Xs[j].copy()
        ho_phase1(ev, Xs, fs, range(n6, N), Xbest, t, T, lb, ub, rng)   # HO Phase 1 for the rest
        X, fit = Xs, fs


# ----------------------------------------------------------------------------- MSHO (yuan_effective_2025)
def msho(ev, lb, ub, dim, max_nfe, rng, N=30):
    """Eqs. (20)-(39), read from the PDF images. Assumption (E is not defined operationally in the
    paper): E = X_safe - x, where X_safe is the safe location of the original HO exploitation step
    (Eq. 16-17, local bounds lb/t, ub/t). Poult uses cosh. i is the 1-based index of the individual.
    The terms with i^15, i^30 and t^15 are evaluated in double precision exactly as written."""
    PI_C = 5.5e-6

    def ml(i0, t, T):                                         # Eqs. (20)-(22), scalar per individual
        i = i0 + 1
        c1 = 1 / 20000 * math.sin(i ** 15 * math.pi / 6 + math.sin(i ** 15 * math.pi / 4)) * math.exp(math.pi / 100 * (N - i) / 4)
        return (1.65 * (i - 1) + 1) * PI_C / 18 + c1

    def strong(t, T):                                         # Eqs. (25)-(28)
        aleph = (math.e - math.e ** 2.7) / (T - 0.5)
        psi = math.e ** 3 - aleph
        c2 = 1 / 3 * math.sin(math.e ** 15 * math.pi / 2 + math.sin(math.e ** 15 * math.pi / 4))
        return math.log(aleph * t + psi) + c2

    def phase3(ev, X, fit, t, T):                             # Eqs. (30)-(39)
        xs = ho_phase3_candidates(X, lb, ub, t, rng)          # safe locations (assumption for E)
        E = xs - X
        w = 2 * rng.random((len(X), 1)) - 1
        poult = t / T * math.cosh(math.pi / t)
        defense = 2 / (1 + abs(1 - poult) ** 2) + 1 / 5 * math.cos(t ** 15 * math.pi / 5)
        qnt = 1e-20 * T / t
        C3 = np.empty((len(X), 1))
        for i0 in range(len(X)):
            i = i0 + 1
            c4 = 0.1 ** 22 * (math.sin(i ** 30 * math.pi / 2) + math.cos(i ** 15 * math.pi / 4) * math.exp(math.pi / 100 * (N - i) / 4))
            ht = qnt * math.cos(math.pi / 2 * 2 * (i - 1)) ** 2 + c4
            C3[i0] = defense * ht
        cand = np.clip(X + (1 - w) * C3 * X + w * E, lb, ub)
        greedy(ev, X, fit, cand)

    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, ml=ml, strong=strong, phase3=phase3)


# ----------------------------------------------------------------------------- ROHO (wen_modified_2025)
def roho(ev, lb, ub, dim, max_nfe, rng, N=30):
    """Random opposition-based learning after each Phase 1 and Phase 2 update (Algorithm 1, Eqs. 19-20):
    x_op = lb + ub - x + r (ub - lb), r scalar; greedy. Assumptions: clipping to the bounds (not stated;
    the printed formula leaves the box for most x); N = 30 (benchmark population not stated)."""
    def opp(ev, X, fit, idx):
        idx = np.asarray(idx)
        r = rng.random((len(idx), 1))
        cand = np.clip(lb + ub - X[idx] + r * (ub - lb), lb, ub)
        greedy(ev, X, fit, cand, idx)
    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, after_p1=opp, after_p2=opp, extra_fe=N)


# ----------------------------------------------------------------------------- ICO-HO (minocha_adaptive_2025)
def icoho(ev, lb, ub, dim, max_nfe, rng, N=30):
    """Fourth phase, Eqs. (18)-(19): HO_i*rand +/- HO_L*cos(pi*t/(2T)) with probability 0.5 each; greedy.
    Assumptions: rand scalar per individual; clipping to the bounds; N = 30 (not stated)."""
    def ico(ev, X, fit, Xbest, t, T):
        ib = int(np.argmin(fit)); L = X[ib]
        c = math.cos(math.pi * t / (2 * T))
        r = rng.random((len(X), 1))
        sgn = np.where(rng.random((len(X), 1)) < 0.5, 1.0, -1.0)
        cand = np.clip(X * r + sgn * L * c, lb, ub)
        greedy(ev, X, fit, cand)
    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, extra=(ico,), extra_fe=N)


# ----------------------------------------------------------------------------- sensitivity runs (24.11.2026)
def eboho_n30(ev, lb, ub, dim, max_nfe, rng):
    """EBOHO with N = 30 instead of the authors' N = 100."""
    eboho(ev, lb, ub, dim, max_nfe, rng, N=30)


def meho_ng(ev, lb, ub, dim, max_nfe, rng):
    """MEHO without greedy selection in the evolution moves of the development and exploration groups."""
    meho(ev, lb, ub, dim, max_nfe, rng, greedy_evo=False)


def meho_woa(ev, lb, ub, dim, max_nfe, rng):
    """MEHO with the WOA step of the original WOA instead of the printed Eq. (52) (sensitivity run)."""
    meho(ev, lb, ub, dim, max_nfe, rng, woa_standard=True)


# ----------------------------------------------------------------------------- EHO (mou_enhanced_2025)
def eho(ev, lb, ub, dim, max_nfe, rng, N=30, scalar_t=False):
    """Initialization: LHS (Eq. 19, on [lb, ub]) + adaptive lens reverse learning with k = i (Eq. 22); the best N
    of the 2N points are kept. Phase 3: the safe position X_HS of HO (Eq. 16) is perturbed by
    X_HS* = X_HS + X_HS * t(nu) (Eqs. 23-24) and the better of the two is kept (Eq. 25), then greedy selection.
    Assumptions: nu = current iteration t, as in the adaptive t-distribution mutation of Yang et al. (2021,
    Appl. Sci. 11:11192), whose update equation is identical; one t-variate per dimension; clipping to the bounds;
    the perturbation follows Phase 3 as in the body text, flowchart and Eq. (25) (the abstract says exploration phase)."""
    def init(ev, N):
        P = (np.argsort(rng.random((N, dim)), axis=0) + rng.random((N, dim))) / N    # Latin hypercube sample
        X = lb + P * (ub - lb)
        i = np.arange(1, N + 1)[:, None]
        Xo = np.clip((ub + lb) / 2 + (ub + lb) / (2 * i) - X / i, lb, ub)
        A = np.vstack([X, Xo]); fa = ev(A)
        o = np.argsort(fa, kind='stable')[:N]
        return A[o].copy(), fa[o].copy(), 2 * N

    def phase3(ev, X, fit, t, T):
        xs = ho_phase3_candidates(X, lb, ub, t, rng)
        tv = rng.standard_t(t, size=(len(xs), 1)) if scalar_t else rng.standard_t(t, size=xs.shape)
        xp = np.clip(xs + xs * tv, lb, ub)              # EHO_ST (sensitivity): one t-variate per individual
        fs = ev(xs); fp = ev(xp)
        better = fp < fs
        cand = np.where(better[:, None], xp, xs); fc = np.where(better, fp, fs)
        acc = fc < fit
        X[acc] = cand[acc]; fit[acc] = fc[acc]

    run_ho_engine(ev, lb, ub, dim, max_nfe, rng, N=N, init=init, phase3=phase3, extra_fe=N)


def eho_st(ev, lb, ub, dim, max_nfe, rng):
    """EHO with one t-variate per individual instead of one per dimension (sensitivity run)."""
    eho(ev, lb, ub, dim, max_nfe, rng, scalar_t=True)


ALGS = {'HO': ho, 'FHO': fho, 'EBOHO': eboho, 'MEHO': meho, 'IHOA': ihoa, 'IHO_LI': iho_li, 'MSHO': msho, 'ROHO': roho, 'ICOHO': icoho, 'EBOHO_N30': eboho_n30, 'MEHO_NG': meho_ng, 'MEHO_WOA': meho_woa, 'EHO': eho, 'EHO_ST': eho_st}
