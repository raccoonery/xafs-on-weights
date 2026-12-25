#!/usr/bin/env python3
"""Flat tables for the Hugging Face dataset: data/shells.csv and data/pairs.csv. Needs ./cache from integer_xafs.py."""
import csv
import numpy as np
from integer_xafs import CACHE, HERE, MODELS, chi_of, unit

shells, pairs = [], []
for repo in MODELS:
    f = CACHE / (repo.replace('/', '__') + '.npz')
    if not f.exists(): continue
    X = unit(np.load(f)['E'].astype(np.float64)); C = X @ X.T
    shells += [(repo, R, round(float(c), 5)) for R, c in enumerate(chi_of(C, 1000), 1)]
    for h in range(1, 10):
        for k in range(9):
            b = 100 * h + 10 * k
            pairs.append((repo, 'tens', b + 9, b + 10, round(float(C[b + 9, b + 10]), 5), b + 19, b, round(float(C[b + 19, b]), 5)))
        if h < 9:
            b = 100 * h
            pairs.append((repo, 'hundreds', b + 99, b + 100, round(float(C[b + 99, b + 100]), 5), b + 199, b, round(float(C[b + 199, b]), 5)))
(HERE / 'data').mkdir(exist_ok=True)
for name, head, rows in (('shells', ('model', 'distance', 'mean_cosine'), shells),
                         ('pairs', ('model', 'carry', 'near_a', 'near_b', 'near_cosine', 'far_a', 'far_b', 'far_cosine'), pairs)):
    with open(HERE / f'data/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print(name, len(rows))
