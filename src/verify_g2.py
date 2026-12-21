"""Re-runs a random sample of finished runs with the same seeds and compares the results bit by bit.
Usage: python verify_g2.py """
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, glob, json, random, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_g2

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=36); ap.add_argument('--workers', type=int, default=18)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(HERE, '..', 'results', '*', '*.json')))
    random.Random(20261124).shuffle(files)
    pick = files[:a.n]
    out = os.path.join(HERE, '..', 'dogrulama'); chash = run_g2.code_hash()
    tasks = []
    for f in pick:
        r = json.load(open(f)); tasks.append((r['alg'], r['func'], r['D'], r['run'], out, chash))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(run_g2.one_run, tasks))
    import numpy, platform
    lines = [f'numpy {numpy.__version__}, python {platform.python_version()}, code {chash}']
    same = 0
    for f, t in zip(pick, tasks):
        r0 = json.load(open(f)); r1 = json.load(open(os.path.join(out, t[0], os.path.basename(f))))
        eq = r0['raw_error'] == r1['raw_error'] and r0['xbest'] == r1['xbest']
        same += eq
        lines.append(f"{os.path.basename(f)}  original {r0['raw_error']:.10g} (numpy {r0.get('numpy')})  rerun {r1['raw_error']:.10g}  {'IDENTICAL' if eq else 'DIFFERENT'}")
    lines.insert(1, f'{same}/{len(pick)} identical')
    open(os.path.join(HERE, '..', 'dogrulama_rapor.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:2]))
