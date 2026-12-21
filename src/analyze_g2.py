"""Analysis of the results: mean/std/median error tables, Friedman ranks with Holm post-hoc
against the best-ranked algorithm, and per-function Wilcoxon rank-sum tests of each variant against HO
(Holm correction over the 12 functions). Writes results/../analysis/*.csv 
Usage: python analyze_g2.py [--results ../results] [--out ../analysis]
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
from scipy import stats


def md(d, floatfmt='.3g'):
    try:
        return d.to_markdown(floatfmt=floatfmt)
    except ImportError:          # tabulate not installed
        return '```\n' + d.to_string() + '\n```'


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(here, '..', 'results'))
    ap.add_argument('--out', default=os.path.join(here, '..', 'analysis'))
    ap.add_argument('--csv', default=None, help='read results_combined.csv instead of the JSON files')
    a = ap.parse_args()
    if a.csv:
        df = pd.read_csv(a.csv)
    else:
        rows = [json.load(open(f)) for f in glob.glob(os.path.join(a.results, '*', '*.json'))]
        df = pd.DataFrame(rows)
    df = df[[c for c in ['alg', 'func', 'D', 'run', 'error', 'nfe', 'max_nfe', 'n_infeasible', 'seconds', 'code'] if c in df.columns]]
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, 'all_runs.csv'), index=False)
    lines = [f'# G2 analysis\n', f'Runs: {len(df)}; code versions: {sorted(df.code.unique())}\n']
    g = df.groupby(['D', 'func', 'alg'])['error']
    summ = g.agg(['mean', 'std', 'median', 'min', 'max', 'count']).reset_index()
    summ.to_csv(os.path.join(a.out, 'summary_errors.csv'), index=False)
    for D in sorted(df.D.unique()):
        s = summ[summ.D == D].pivot(index='func', columns='alg', values='mean')
        algs = list(s.columns)
        ranks = s.rank(axis=1, method='average')
        mr = ranks.mean().sort_values()
        lines.append(f'\n## D = {D}\n\nMean error per function:\n\n' + md(s, '.3e') + '\n')
        lines.append('\nFriedman mean ranks (lower is better):\n\n' + md(mr.to_frame('rank'), '.2f') + '\n')
        if len(algs) > 2 and len(s) > 1:
            chi, p = stats.friedmanchisquare(*[s[c].values for c in algs])
            k, n = len(algs), len(s)
            se = np.sqrt(k * (k + 1) / (6.0 * n))
            ctrl = mr.index[0]
            others = [c for c in mr.index if c != ctrl]
            z = [(mr[c] - mr[ctrl]) / se for c in others]
            pz = [2 * (1 - stats.norm.cdf(abs(v))) for v in z]
            ph = holm(pz)
            lines.append(f'\nFriedman chi2 = {chi:.2f}, p = {p:.2e} (k = {k}, n = {n}). Holm post-hoc vs {ctrl}:\n\n'
                         + md(pd.DataFrame({'z': z, 'p': pz, 'p_holm': ph}, index=others), '.3g') + '\n')
        if 'HO' in algs:
            res = []
            for al in [c for c in algs if c != 'HO']:
                ps, signs = [], []
                for fn in sorted(df.func.unique()):
                    x = df[(df.D == D) & (df.func == fn) & (df.alg == al)].error.values
                    y = df[(df.D == D) & (df.func == fn) & (df.alg == 'HO')].error.values
                    if len(x) == 0 or len(y) == 0:
                        continue
                    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
                        ps.append(1.0)
                    else:
                        ps.append(stats.mannwhitneyu(x, y, alternative='two-sided').pvalue)
                    signs.append(np.sign(np.median(y) - np.median(x)) if np.median(x) != np.median(y)
                                 else np.sign(np.mean(y) - np.mean(x)))
                ph = holm(ps)
                w = sum(1 for p_, s_ in zip(ph, signs) if p_ < 0.05 and s_ > 0)
                l_ = sum(1 for p_, s_ in zip(ph, signs) if p_ < 0.05 and s_ < 0)
                res.append((al, w, len(ps) - w - l_, l_))
            lines.append('\nWilcoxon rank-sum vs HO (Holm over functions, alpha = 0.05): better / no difference / worse\n\n'
                         + pd.DataFrame(res, columns=['alg', 'better', 'no diff.', 'worse']).set_index('alg').pipe(md) + '\n')
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
