#!/usr/bin/env python3
"""Alternate two compiled benchmark_phoenix_finished binaries on one CPU."""
import csv
import io
import math
import statistics
import subprocess
import sys

if len(sys.argv) != 6:
    raise SystemExit('usage: compare_phoenix_finished.py BEFORE AFTER CPU PATHS REPEATS')
before, after, cpu, paths, repeats = sys.argv[1:]
repeats = int(repeats)
if repeats < 1:
    raise SystemExit('REPEATS must be positive')
times = [{}, {}]
reference = [None, None]
max_delta = [0.0] * 4
for i in range(repeats):
    for side in ((0, 1) if i % 2 == 0 else (1, 0)):
        output = subprocess.check_output(['taskset', '-c', cpu, (before, after)[side], paths], text=True)
        rows = list(csv.reader(io.StringIO(output)))
        stats = [(r[0], r[1], *r[3:]) for r in rows]
        for row in stats:
            if not all(math.isfinite(float(x)) for x in row[2:]):
                raise SystemExit(f'non-finite statistic: {row}')
        if reference[side] is None:
            reference[side] = stats
        elif stats != reference[side]:
            raise SystemExit(f'non-repeatable statistics in binary {side}')
        if reference[0] is not None and reference[1] is not None:
            if len(reference[0]) != len(reference[1]):
                raise SystemExit('quote count differs')
            for old, new in zip(*reference):
                if old[:2] != new[:2]:
                    raise SystemExit('quote ordering differs')
                for j, (x, y) in enumerate(zip(old[2:], new[2:])):
                    x, y = float(x), float(y)
                    delta = abs(x - y)
                    max_delta[j] = max(max_delta[j], delta)
                    if delta > 1e-7 + 1e-10 * max(abs(x), abs(y)):
                        raise SystemExit(f'statistic outside tolerance: {old}, {new}')
        for row in rows:
            if row[1] == '0':
                times[side].setdefault(row[0], []).append(float(row[2]))
print('case,before_ms,after_ms,before_over_after')
for name in times[0]:
    a, b = (statistics.median(t[name]) for t in times)
    print(f'{name},{a:.3f},{b:.3f},{a/b:.3f}')
print('Each binary is exactly repeatable; maximum absolute differences (mean, SE, difference, difference SE):', *max_delta, file=sys.stderr)
