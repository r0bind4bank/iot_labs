#!/usr/bin/env python3
"""
Average a tegrastats log -> one row of the MAXN vs 5 W table.

On the Jetson HOST (not inside the container), while the classifier runs live:
    sudo nvpmodel -m 0                                   # MAXN   (-m 1 for 5 W)
    sudo tegrastats --interval 1000 --logfile maxn.log & # sudo: without it there are no POM_* power rails
    sleep 60; sudo tegrastats --stop
    python3 tegrastats_summary.py maxn.log 5w.log
"""
import re
import sys

PATTERNS = {
    'RAM_MB': r'RAM (\d+)/\d+MB',
    'GPU_%': r'GR3D_FREQ (\d+)%',
    'GPU_C': r'GPU@([\d.]+)C',
    'CPU_C': r'CPU@([\d.]+)C',
    'P_IN_mW': r'POM_5V_IN (\d+)/',
    'P_GPU_mW': r'POM_5V_GPU (\d+)/',
    'P_CPU_mW': r'POM_5V_CPU (\d+)/',
}


def summarise(path):
    vals = {k: [] for k in PATTERNS}
    cpu = []
    n = 0
    with open(path) as f:
        for line in f:
            if 'RAM' not in line:
                continue
            n += 1
            for k, p in PATTERNS.items():
                m = re.search(p, line)
                if m:
                    vals[k].append(float(m.group(1)))
            m = re.search(r'CPU \[([^\]]*)\]', line)
            if m:  # mean load over the cores that are on, e.g. [12%@1479,3%@1479,off,off]
                loads = [float(x) for x in re.findall(r'(\d+)%@', m.group(1))]
                if loads:
                    cpu.append(sum(loads) / len(loads))
    out = {'samples': n, 'CPU_%': sum(cpu) / len(cpu) if cpu else float('nan')}
    for k, v in vals.items():
        out[k] = sum(v) / len(v) if v else float('nan')
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cols = ['samples', 'GPU_%', 'CPU_%', 'RAM_MB', 'GPU_C', 'CPU_C', 'P_IN_mW', 'P_GPU_mW', 'P_CPU_mW']
    print('| log | ' + ' | '.join(cols) + ' |')
    print('|---|' + '---:|' * len(cols))
    for p in sys.argv[1:]:
        s = summarise(p)
        print('| %s | ' % p + ' | '.join('%.0f' % s[c] if c == 'samples' else '%.1f' % s[c] for c in cols) + ' |')
