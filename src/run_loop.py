"""Unattended driver: runs run_g2.py for the algorithms listed in algs.txt, restarts it after a crash,
and, when everything listed is finished, waits for algs.txt to change (new algorithms can be added
while you are away).
Usage: python run_loop.py
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, '..', 'calisma_gunlugu.txt')


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as fh:
        fh.write(line + '\n')


def read_algs():
    with open(os.path.join(HERE, 'algs.txt'), encoding='utf-8') as fh:
        return [l.split('#')[0].strip() for l in fh if l.split('#')[0].strip()]


def missing(algs, runs=30):
    n = 0
    for al in algs:
        for D in (10, 20):
            for fn in range(1, 13):
                for r in range(1, runs + 1):
                    if not os.path.exists(os.path.join(HERE, '..', 'results', al, f'{al}_F{fn}_D{D}_r{r:02d}.json')):
                        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--hours', type=float, default=10.0)
    a = ap.parse_args()
    end = time.time() + 3600 * a.hours
    stop = os.path.join(HERE, 'DURDUR.txt')
    crashes = 0
    log(f'run_loop started: workers={a.workers}, hours={a.hours}')
    while time.time() < end and not os.path.exists(stop):
        algs = read_algs()
        m = missing(algs)
        if m == 0:
            time.sleep(300)          # wait for new algorithms in algs.txt
            continue
        log(f'starting run_g2 for {algs} ({m} runs missing)')
        with open(LOG, 'a', encoding='utf-8') as fh:
            p = subprocess.Popen([sys.executable, os.path.join(HERE, 'run_g2.py'), '--workers', str(a.workers),
                                  '--algs'] + algs, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            # watchdog: stop on DURDUR.txt; restart if no new result file for 30 minutes
            last = time.time(); seen = m
            while p.poll() is None:
                time.sleep(60)
                if os.path.exists(stop):
                    p.kill(); log('DURDUR.txt found, run_g2 stopped'); break
                cur = missing(algs)
                if cur < seen:
                    seen, last = cur, time.time()
                elif time.time() - last > 1800:
                    p.kill(); p.wait(); log('no progress for 30 min, run_g2 killed for restart'); break
        if p.returncode is None:
            p.returncode = -1
        if p.returncode != 0:
            crashes += 1
            log(f'run_g2 exited with code {p.returncode} (crash {crashes})')
            if crashes >= 5:
                log('too many crashes, stopping'); break
            time.sleep(60)
    log('run_loop finished')


if __name__ == '__main__':
    main()
