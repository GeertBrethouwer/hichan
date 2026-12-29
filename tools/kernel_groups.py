#!/usr/bin/env python3
"""GPU kernel time of one Nsight Systems report, summed per HiCHAN routine and per kernel.

    nsys export --type sqlite -o rank0.sqlite rank0.nsys-rep
    python3 kernel_groups.py rank0.sqlite [nsteps]
or from the csv of the kernel summary:
    nsys stats -q -r cuda_gpu_kern_sum -f csv rank0.nsys-rep > kern.csv
    python3 kernel_groups.py kern.csv [nsteps]

nvfortran names an OpenACC kernel <module>_<routine>_<line>_gpu (and _gpu__red for the reduction part), e.g.
mod_ysolve_pressure_step_implicit_1306_gpu: the routine is pressure_step_implicit of mod_ysolve. Kernels of
cuFFT, cuDecomp and NCCL keep their base name. With nsteps the time per step is given too.
"""
import csv
import re
import sqlite3
import sys
from collections import defaultdict

_ACC = re.compile(r'^(mod_[a-z0-9]+)_(\w+?)_(\d+)_gpu(__red)?$')


def base(name):
    """cuFFT/cuDecomp/NCCL kernel name without return type, namespace and template/argument list."""
    n = name.strip()
    n = re.sub(r'^(void|static|__global__)\s+', '', n)
    n = re.split(r'[<(]', n, maxsplit=1)[0]
    return n.split('::')[-1] or name.strip()


def routine(name):
    m = _ACC.match(name.strip())
    return f'{m.group(1)}::{m.group(2)}' if m else base(name)


def kernel(name):
    m = _ACC.match(name.strip())
    if m:
        return f'{m.group(1)}::{m.group(2)} line {m.group(3)}' + (' (reduction)' if m.group(4) else '')
    return base(name)


def from_csv(f):
    rows = list(csv.reader(open(f, errors='replace')))
    for h, r in enumerate(rows):
        if any('Total Time' in c for c in r) and any(c.strip() == 'Name' for c in r):
            break
    else:
        sys.exit('kernel_groups.py: no csv header with Total Time and Name')
    hd = [c.strip() for c in rows[h]]
    it = next(i for i, c in enumerate(hd) if c.startswith('Total Time'))
    inm = hd.index('Name')
    ii = next((i for i, c in enumerate(hd) if c in ('Instances', 'Count', 'Calls')), None)
    recs = []
    for r in rows[h + 1:]:
        if len(r) <= max(it, inm):
            continue
        try:
            t = float(r[it]) * 1e-6
        except ValueError:
            continue
        n = int(float(r[ii])) if ii is not None and r[ii].strip() else 0
        recs.append((r[inm], t, n))
    return recs


def from_sqlite(f):
    db = sqlite3.connect(f)
    cols = [r[1] for r in db.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
    nm = 'demangledName' if 'demangledName' in cols else 'shortName'
    S = dict(db.execute('select id, value from StringIds'))
    agg = defaultdict(lambda: [0.0, 0])
    for n, t in db.execute(f'select {nm}, end - start from CUPTI_ACTIVITY_KIND_KERNEL'):
        name = S.get(n, str(n)) if isinstance(n, int) else str(n)
        agg[name][0] += t * 1e-6
        agg[name][1] += 1
    return [(k, t, c) for k, (t, c) in agg.items()]


def table(title, d, tot, nst, nmax):
    print(f'\n{title}: total kernel time {tot:.1f} ms' + (f' ({tot / nst:.2f} ms per step)' if nst else ''))
    print('          ms      %  launches' + ('  ms/step' if nst else '') + '  name')
    for k, (t, n) in sorted(d.items(), key=lambda x: -x[1][0])[:nmax]:
        per = f' {t / nst:8.2f}' if nst else ''
        print(f'  {t:10.1f} {100 * t / max(tot, 1e-30):6.1f} {n:9d}{per}  {k}')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    nst = float(sys.argv[2]) if len(sys.argv) > 2 else None
    recs = from_sqlite(sys.argv[1]) if sys.argv[1].endswith('.sqlite') else from_csv(sys.argv[1])
    byr, byk = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    tot = 0.0
    for name, t, n in recs:
        tot += t
        for d, key in ((byr, routine(name)), (byk, kernel(name))):
            d[key][0] += t
            d[key][1] += n
    table('per HiCHAN routine', byr, tot, nst, 40)
    table('largest kernels', byk, tot, nst, 40)
    return 0


def _selftest():
    for n, r, k in [('mod_ysolve_pressure_step_implicit_1306_gpu', 'mod_ysolve::pressure_step_implicit',
                     'mod_ysolve::pressure_step_implicit line 1306'),
                    ('mod_ysolve_pressure_step_implicit_1306_gpu__red', 'mod_ysolve::pressure_step_implicit',
                     'mod_ysolve::pressure_step_implicit line 1306 (reduction)'),
                    ('mod_rk_spec_mul_63_gpu', 'mod_rk::spec_mul', 'mod_rk::spec_mul line 63'),
                    ('ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096>)', 'ncclDevKernel_SendRecv',
                     'ncclDevKernel_SendRecv'),
                    ('void regular_fft<128u, 2u>(...)', 'regular_fft', 'regular_fft')]:
        ok = routine(n) == r and kernel(n) == k
        print('ok  ' if ok else 'FAIL', n, '->', routine(n), '|', kernel(n))


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        _selftest()
        sys.exit(0)
    sys.exit(main())
