#!/usr/bin/env python3
"""Heat or dilution? Two ways to spoil the sample, and what each does to the lines.

noise : add random vectors to the embeddings. Every pair loses the same fraction, so every period should fade alike.
heat  : move each number a random whole step along the number line (n takes the vector of n+delta). A Debye-Waller factor:
        a period P should fade by |E exp(2 pi i delta / P)|^2, so short periods should die first. That curve is computed
        from delta's distribution, not fitted.

  python3 disorder.py            # after integer_xafs.py, which fills ./cache
"""
import json
import numpy as np
from integer_xafs import CACHE, MODELS, OUT, unit

PERIODS = (2, 2.5, 5, 10, 50, 100)
NOISE, HEAT, DRAWS = (0.25, 0.5, 1.0, 2.0), (0.3, 0.5, 0.75, 1.0, 1.5, 2.0), 20


def power(X):
    """strength of each period, read straight along the number line"""
    n = np.arange(1000)
    return np.array([(np.abs((np.hanning(1000) * np.exp(-2j * np.pi * n / P)) @ X) ** 2).sum() for P in PERIODS])


def main():
    rng = np.random.default_rng(0); out = {}
    for repo in MODELS:
        f = CACHE / (repo.replace('/', '__') + '.npz')
        if not f.exists(): continue
        E = np.load(f)['E'].astype(np.float64); X = unit(E)
        shuf = np.mean([power(X[rng.permutation(1000)]) for _ in range(50)], 0)      # what no order at all gives
        base = power(X) - shuf; res = dict(noise={}, heat={}, heat_predicted={})
        rms = np.sqrt(((E - E.mean(0)) ** 2).mean())
        for s in NOISE:
            r = np.mean([power(unit(E + s * rms * rng.standard_normal(E.shape))) for _ in range(DRAWS)], 0)
            res['noise'][s] = ((r - shuf) / base).round(4).tolist()
        for s in HEAT:
            got, d_all = [], []
            for _ in range(DRAWS):
                d = np.rint(rng.normal(0, s, 1000)).astype(int); m = np.arange(1000) + d
                m = np.where(m < 0, -m, np.where(m > 999, 1998 - m, m)); d_all.append(m - np.arange(1000))
                got.append(power(X[m]))
            d_all = np.concatenate(d_all)
            res['heat'][s] = ((np.mean(got, 0) - shuf) / base).round(4).tolist()
            res['heat_predicted'][s] = [round(float(abs(np.exp(2j * np.pi * d_all / P).mean()) ** 2), 4) for P in PERIODS]
        out[repo] = res
        print(repo, '\n  surviving fraction at periods', PERIODS)
        for k in NOISE: print(f'  noise {k:4}   ', ' '.join(f'{v:6.3f}' for v in res['noise'][k]))
        for k in HEAT: print(f'  heat  {k:4}   ', ' '.join(f'{v:6.3f}' for v in res['heat'][k]), '\n   predicted   ', ' '.join(f'{v:6.3f}' for v in res['heat_predicted'][k]))
    (OUT / 'disorder.json').write_text(json.dumps(dict(periods=PERIODS, models=out), indent=1))


if __name__ == '__main__':
    main()
