"""Survey G2 experiment: original HO vs published HO variants on CEC 2022.

Usage (from this folder):
    python run_g2.py                                # full experiment (all algorithms, D = 10 and 20, 30 runs)
    python run_g2.py --pilot --workers 18           # pilot: 2 runs per algorithm/function/dimension
    python run_g2.py --algs HO FHO --dims 10 ...    # subsets

Each run is written to results/<ALG>/<ALG>_F<f>_D<D>_r<run>.json as soon as it finishes; existing
files are skipped, so an interrupted experiment can simply be started again.
Budget: CEC 2022 official maximum number of evaluations (200 000 for D = 10, 1 000 000 for D = 20).
Error = best feasible value - F*, values below 1e-8 are reported as 0 (CEC convention).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError as FutTimeout
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEED_BASE = 20261123
MAXFE = {10: 200_000, 20: 1_000_000}
CP_FRAC = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALG_ORDER = ['HO', 'FHO', 'EBOHO', 'MEHO', 'IHOA', 'IHO_LI', 'MSHO', 'ROHO', 'ICOHO', 'EBOHO_N30', 'MEHO_NG', 'MEHO_WOA', 'EHO', 'EHO_ST']   # index is part of the seed; append only


def code_hash():
    h = hashlib.sha256()
    for fn in ('cec2022.py', 'common.py', 'algorithms.py', 'run_g2.py'):
        with open(os.path.join(HERE, fn), 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:12]


def combine(outdir):
    """Writes all finished runs to <outdir>/../results_combined.csv (one file to monitor progress)."""
    import csv, glob
    rows = []
    for f in glob.glob(os.path.join(outdir, '*', '*.json')):
        try:
            with open(f) as fh:
                r = json.load(fh)
            rows.append([r['alg'], r['func'], r['D'], r['run'], r['error'], r['nfe'], r['n_infeasible'], r['seconds'], r['code']])
        except Exception:
            pass
    path = os.path.join(outdir, '..', os.path.basename(os.path.normpath(outdir)) + '_combined.csv')
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['alg', 'func', 'D', 'run', 'error', 'nfe', 'n_infeasible', 'seconds', 'code'])
        w.writerows(sorted(rows))
    os.replace(tmp, path)


def one_run(task):
    import numpy as np
    from cec2022 import CEC2022
    from common import Evaluator, BudgetExhausted
    from algorithms import ALGS
    alg, fn, D, run, outdir, chash = task
    path = os.path.join(outdir, alg, f'{alg}_F{fn}_D{D}_r{run:02d}.json')
    if os.path.exists(path):
        return path, 'skip', 0.0
    p = CEC2022(fn, D)
    lb, ub = -100.0 * np.ones(D), 100.0 * np.ones(D)
    B = MAXFE[D]
    seed = [SEED_BASE, ALG_ORDER.index(alg), fn, D, run]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    ev = Evaluator(p, lb, ub, B, checkpoints=[max(1, int(round(c * B))) for c in CP_FRAC])
    t0 = time.time()
    try:
        ALGS[alg](ev, lb, ub, D, B, rng)
    except BudgetExhausted:
        pass
    dt = time.time() - t0
    err = ev.best - p.fopt
    conv = [float(c - p.fopt) for c in ev.conv]
    rec = dict(alg=alg, func=fn, D=D, run=run, seed=seed, error=(0.0 if err < 1e-8 else float(err)),
               raw_error=float(err), nfe=ev.nfe, max_nfe=B, n_infeasible=ev.n_infeasible,
               conv_frac=CP_FRAC[:len(conv)], conv_error=conv, seconds=round(dt, 2),
               xbest=[float(v) for v in ev.xbest], code=chash, python=platform.python_version(),
               numpy=np.__version__, host=platform.node())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(rec, fh)
    os.replace(tmp, path)
    return path, 'done', dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--algs', nargs='+', default=ALG_ORDER)
    ap.add_argument('--dims', nargs='+', type=int, default=[10, 20])
    ap.add_argument('--funcs', nargs='+', type=int, default=list(range(1, 13)))
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--pilot', action='store_true', help='2 runs, written to results_pilot/')
    ap.add_argument('--outdir', default=None, help='output folder name next to src (e.g. results_duyarlilik)')
    a = ap.parse_args()
    runs = 2 if a.pilot else a.runs
    outdir = os.path.join(HERE, '..', a.outdir if a.outdir else ('results_pilot' if a.pilot else 'results'))
    chash = code_hash()
    # longest tasks first (D = 20, slow algorithms) for better load balance
    slow = {'FHO': 3, 'IHO_LI': 2}
    tasks = [(al, fn, D, r, outdir, chash) for D in sorted(a.dims, reverse=True) for al in a.algs
             for fn in a.funcs for r in range(1, runs + 1)]
    tasks.sort(key=lambda t: (-t[2], -slow.get(t[0], 1)))
    todo = [t for t in tasks if not os.path.exists(os.path.join(outdir, t[0], f'{t[0]}_F{t[1]}_D{t[2]}_r{t[3]:02d}.json'))]
    print(f'code {chash} | {len(tasks)} runs, {len(tasks) - len(todo)} already done, {len(todo)} to do | '
          f'workers {a.workers} | output {os.path.abspath(outdir)}', flush=True)
    if not todo:
        return
    t0 = time.time(); n = 0
    # A worker that dies (e.g. killed by the OS) made multiprocessing.Pool wait forever (23.11.2026);
    # the executor raises BrokenProcessPool instead, the run exits with code 2 and run_loop.py
    # restarts it (finished runs are skipped). run_loop.py also restarts after 30 min without progress.
    # 24.11.2026: max_tasks_per_child=50 removed; with 18 workers the run stopped after exactly 900 tasks
    # (= 18 x 50), i.e. the retired workers were not replaced (Python 3.14 on Windows).
    ex = ProcessPoolExecutor(max_workers=a.workers)
    futs = [ex.submit(one_run, t) for t in todo]
    try:
        for fu in as_completed(futs, timeout=None):
            path, status, dt = fu.result()
            n += 1
            el = time.time() - t0
            eta = el / n * (len(todo) - n)
            if n % 50 == 0 or n == len(todo):
                combine(outdir)
            if n % 10 == 0 or n == len(todo):
                print(f'{n}/{len(todo)} done | elapsed {el/3600:.2f} h | remaining ~{eta/3600:.2f} h | last: '
                      f'{os.path.basename(path)} {dt:.0f}s', flush=True)
    except BrokenProcessPool as e:
        combine(outdir)
        print(f'worker process died ({e}); exiting for restart', flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
        os._exit(2)
    ex.shutdown()
    print('finished', flush=True)


if __name__ == '__main__':
    main()
