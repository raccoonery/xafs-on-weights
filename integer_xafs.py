#!/usr/bin/env python3
"""XAFS-shaped look at how a language model stores the numbers 0..999. NumPy only, no GPU, no model run.

Absorber = the integers 0..999, in models where each one is a single token.
chi(R)   = mean cosine between the embeddings of n and n+R, averaged over every n (centred first).
Only those 1,000 rows of the embedding are downloaded (HTTP range requests), a few MB per model.

  python3 integer_xafs.py                       # the default set of models
  python3 integer_xafs.py some-org/some-model   # yours
"""
import json, sys, urllib.error, urllib.request
from pathlib import Path
import numpy as np

HUB = 'https://huggingface.co/{}/resolve/main/{}'
MODELS = ['LiquidAI/LFM2.5-350M', 'LiquidAI/LFM2.5-1.2B-Instruct', 'allenai/OLMo-2-0425-1B',
          'unsloth/Llama-3.2-1B', 'microsoft/phi-4', 'openai/gpt-oss-20b', 'deepseek-ai/DeepSeek-V3',
          'Qwen/Qwen3-0.6B']
NAMES = ('model.embed_tokens.weight', 'model.language_model.embed_tokens.weight', 'wte.weight',
         'transformer.wte.weight', 'language_model.model.embed_tokens.weight')
PERIODS = (2, 2.5, 10 / 3, 5, 10, 50, 100)
HERE = Path(__file__).resolve().parent; OUT, CACHE = HERE / 'results', HERE / 'cache'


def get(url, a=None, b=None):
    h = {'User-Agent': 'integer-xafs'}
    if a is not None:
        h['Range'] = f'bytes={a}-{b}'
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        if a is not None and r.status != 206:
            raise RuntimeError('server ignored the range request')
        return r.read()


def integer_ids(repo):
    v = json.loads(get(HUB.format(repo, 'tokenizer.json')))['model']['vocab']
    return [v.get(str(n)) for n in range(1000)]


def rows(repo, ids):
    """just these rows of the embedding matrix (kept in ./cache, so a second run is quick)"""
    CACHE.mkdir(exist_ok=True); f = CACHE / (repo.replace('/', '__') + '.npz')
    if f.exists():
        z = np.load(f); return z['E'].astype(np.float64), str(z['dtype'])
    try:
        m = json.loads(get(HUB.format(repo, 'model.safetensors.index.json')))['weight_map']
        name = next(n for n in NAMES if n in m); url = HUB.format(repo, m[name])
    except urllib.error.HTTPError:
        name, url = None, HUB.format(repo, 'model.safetensors')
    n = int.from_bytes(get(url, 0, 7), 'little')
    head = json.loads(get(url, 8, 7 + n))
    name = name or next(k for k in NAMES if k in head)
    t = head[name]; V, d = t['shape']; w = {'BF16': 2, 'F16': 2, 'F32': 4}[t['dtype']] * d
    base = 8 + n + t['data_offsets'][0]
    order = sorted(set(ids)); runs = [[order[0], order[0]]]
    for i in order[1:]:                                  # merge near neighbours into one request
        if (i - runs[-1][1]) * w < 1 << 18: runs[-1][1] = i
        else: runs.append([i, i])
    got = {}
    for a, b in runs:
        raw = get(url, base + a * w, base + (b + 1) * w - 1)
        for i in range(a, b + 1): got[i] = raw[(i - a) * w:(i - a + 1) * w]
    buf = b''.join(got[i] for i in ids)
    if t['dtype'] == 'BF16': E = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else: E = np.frombuffer(buf, {'F16': np.float16, 'F32': np.float32}[t['dtype']])
    E = E.reshape(len(ids), d).astype(np.float32); np.savez(f, E=E, dtype=t['dtype'])
    return E.astype(np.float64), t['dtype']


def unit(E):
    X = E - E.mean(0)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def chi_of(C, Rmax=500):
    return np.array([np.diagonal(C, R).mean() for R in range(1, Rmax)])


def lines(chi):
    R = np.arange(1, len(chi) + 1)
    osc = (chi - np.polyval(np.polyfit(R, chi, 3), R)) * np.hanning(len(R))
    return {f'{P:.4g}': float(abs((osc * np.exp(-2j * np.pi * R / P)).sum())) for P in PERIODS}


def bump(chi, R):
    """height of chi at R over the average of its two neighbours"""
    return float(chi[R - 1] - (chi[R - 2] + chi[R]) / 2)


def carry(C):
    """number line, or just spelling? Pairs with the same digits in the same slots, near and far apart.
    349,350 (1 apart) against 359,340 (19 apart). 399,400 (1 apart) against 499,300 (199 apart)."""
    t = np.array([[C[100*h + 10*k + 9, 100*h + 10*k + 10], C[100*h + 10*k + 19, 100*h + 10*k]]
                  for h in range(1, 10) for k in range(9)])
    b = np.array([[C[100*h + 99, 100*h + 100], C[100*h + 199, 100*h]] for h in range(1, 9)])
    return dict(tens_near=float(t[:, 0].mean()), tens_far=float(t[:, 1].mean()), tens_wins=int((t[:, 0] > t[:, 1]).sum()), tens_n=81,
                hundreds_near=float(b[:, 0].mean()), hundreds_far=float(b[:, 1].mean()), hundreds_wins=int((b[:, 0] > b[:, 1]).sum()), hundreds_n=8)


def digits(X):
    """how much of 100..999 is one vector per hundreds digit + one per tens digit + one per units digit?"""
    Y = X[100:1000].reshape(9, 10, 10, -1); Y = Y - Y.mean((0, 1, 2)); tot = (Y ** 2).sum()
    h, t, u = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    return dict(hundreds=float(100 * (h ** 2).sum() / tot), tens=float(90 * (t ** 2).sum() / tot),
                units=float(90 * (u ** 2).sum() / tot))


def main(repos):
    OUT.mkdir(exist_ok=True); rng = np.random.default_rng(0); table = []
    for repo in repos:
        ids = integer_ids(repo); have = sum(i is not None for i in ids)
        if have < 1000:
            print(f'{repo}: only {have} of 1000 integers are single tokens, so this sample has no absorber\n')
            table.append(dict(model=repo, integers=have)); continue
        E, dtype = rows(repo, ids); X = unit(E); C = X @ X.T; chi = chi_of(C)
        dig, car = digits(X), carry(C)
        null = []
        for _ in range(200):                             # same vectors, shuffled number labels
            p = rng.permutation(1000); c = chi_of(C[np.ix_(p, p)]); g = digits(X[p])
            null.append([bump(c, 10), bump(c, 100), sum(g.values()), *lines(c).values()])
        null = np.array(null); L = lines(chi)
        row = dict(model=repo, integers=have, dtype=dtype, d=E.shape[1],
                   bump10=bump(chi, 10), bump10_null_max=float(np.abs(null[:, 0]).max()),
                   bump100=bump(chi, 100), bump100_null_max=float(np.abs(null[:, 1]).max()),
                   lines=L, lines_null_max=dict(zip(L, null[:, 3:].max(0).tolist())),
                   digit_share=dig, digit_share_null_mean=float(null[:, 2].mean()),
                   carry=car,
                   chi=chi.round(5).tolist())
        table.append(row)
        print(f"{repo}  ({dtype}, {E.shape[1]} wide)\n"
              f"  chi at R=9,10,11: {chi[8]:.3f} {chi[9]:.3f} {chi[10]:.3f}   R=99,100,101: {chi[98]:.3f} {chi[99]:.3f} {chi[100]:.3f}\n"
              f"  bump at 10: {row['bump10']:.3f} (shuffled labels, worst of 200: {row['bump10_null_max']:.4f})"
              f"   at 100: {row['bump100']:.3f} ({row['bump100_null_max']:.4f})\n"
              f"  lines (over worst shuffle): " + '  '.join(f"{P}:{L[P] / row['lines_null_max'][P]:.0f}x" for P in L) + '\n'
              f"  digits explain: hundreds {dig['hundreds']:.1%} tens {dig['tens']:.1%} units {dig['units']:.1%} (shuffled total {row['digit_share_null_mean']:.1%})\n"
              f"  349~350 {car['tens_near']:.3f} against 359~340 {car['tens_far']:.3f}: nearer wins {car['tens_wins']}/81"
              f"   399~400 {car['hundreds_near']:.3f} against 499~300 {car['hundreds_far']:.3f}: {car['hundreds_wins']}/8\n", flush=True)
    (OUT / 'integers.json').write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:] or MODELS)
