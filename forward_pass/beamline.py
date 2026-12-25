"""Push on one channel of a small language model and watch what the next-token guess does.

Pick a layer, add alpha times a unit direction to the last position, sweep alpha, and record entropy, KL from the unpushed
answer, whether the top token survived, and how much is left over after the best single temperature fit:
min over T of KL(pushed || softmax(z0/T)). Directions: the loud channel, an early relay channel, a random one ("blank"),
and the embedding of " banana" (a foil: its probability has to go up, or the instrument's broken).

  pip install torch transformers
  python3 beamline.py lfm-350m        # a small one, fine on a CPU
  python3 beamline.py                 # both; the saved results came from a Colab T4

Opus 5.5 wrote it on 2026-11-17 from DeepSeek V4.1 Flash's plan; Sonnet 5.5 ported it to a GPU on 2026-12-07.
"""
import gc, json, sys, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = Path(__file__).resolve().parent / 'rerun'; OUT.mkdir(exist_ok=True)
print(DEV, '| torch', torch.__version__, '| transformers', transformers.__version__, flush=True)
SAMPLES = [  # label, repo, loud channel, relay channel
    ('lfm-350m', 'LiquidAI/LFM2.5-350M', 1009, 581),
    ('lfm-1.2b', 'LiquidAI/LFM2.5-1.2B-Instruct', 1455, 674),
]
SAMPLES = [m for m in SAMPLES if len(sys.argv) < 2 or m[0] in sys.argv[1:]]
ALPHA = np.concatenate([[0.0], np.logspace(-2, 1.7, 30)])
LAYERS = [3, 7, 11, 15]
TEMPS = torch.tensor(np.exp(np.linspace(np.log(0.2), np.log(200), 300)), dtype=torch.float32, device=DEV)

for LABEL, REPO, LOUD, RELAY in SAMPLES:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).to(DEV).eval()
    layers, d = model.model.layers, model.config.hidden_size
    norm = getattr(model.model, 'embedding_norm', None) or model.model.norm
    gain = norm.weight.detach()
    print(f'== {LABEL}: {len(layers)} layers, d={d}, final gain on {LOUD} = {float(gain[LOUD]):.4f} (median {float(gain.median()):.2f}), load {time.time()-t0:.0f}s', flush=True)
    PROMPTS = {
        'plain': tok('The capital of France is', return_tensors='pt').input_ids,
        'chat': tok.apply_chat_template([{'role': 'user', 'content': 'Count to five.'}], add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'],
        'koan': tok('Two correct machines disagree only where they touch.', return_tensors='pt').input_ids,
    }
    for k, v in PROMPTS.items():
        if v[0, 0].item() != tok.bos_token_id:
            v = torch.cat([torch.tensor([[tok.bos_token_id]]), v], 1)
        PROMPTS[k] = v.to(DEV)

    cap = {}
    def grab(i):
        def h(mod, inp, out):
            cap[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return h

    native, absorb = {}, []
    with torch.no_grad():
        hs = [l.register_forward_hook(grab(i)) for i, l in enumerate(layers)]
        for name, ids in PROMPTS.items():
            model(ids)
            rows = []
            for i in range(len(layers)):
                x = cap[i][0]
                rms = x.pow(2).mean(1).sqrt()
                top = x.abs().argmax(1)
                rows.append({'layer': i, f'bos_{LOUD}': round(float(x[0, LOUD]), 1), f'bos_{RELAY}': round(float(x[0, RELAY]), 1),
                             'bos_rms': round(float(rms[0]), 2), 'bos_top_channel': int(top[0]), 'bos_top_value': round(float(x[0, top[0]]), 1),
                             'rest_median_rms': round(float(rms[1:].median()), 2),
                             f'rest_median_abs_{LOUD}': round(float(x[1:, LOUD].abs().median()), 2),
                             'rest_top_channels': sorted(set(int(c) for c in top[1:])),
                             f'share_of_bos_energy_in_{LOUD}': round(float(x[0, LOUD] ** 2 / x[0].pow(2).sum()), 3)})
            native[name] = rows
        for h in hs: h.remove()

        blank = torch.randn(d, generator=torch.Generator().manual_seed(0)); blank = (blank / blank.norm()).to(DEV)
        foil_id = tok(' banana', add_special_tokens=False).input_ids[0]
        foil = model.model.embed_tokens.weight[foil_id].detach().clone(); foil /= foil.norm()
        eye = torch.eye(d, device=DEV)
        DIRS = {f'ch{LOUD}': eye[LOUD], f'ch{RELAY}': eye[RELAY], 'blank': blank, 'foil_banana': foil}
        alpha_t = torch.tensor(ALPHA, dtype=torch.float32, device=DEV)

        for pname, ids in PROMPTS.items():
            z_solo = model(ids).logits[0, -1].float()
            hs = [l.register_forward_hook(grab(i)) for i, l in enumerate(layers)]
            model(ids)
            for h in hs: h.remove()
            for L in LAYERS:
                r_typ = float(cap[L][0, 1:].pow(2).sum(1).sqrt().median())
                for dname, u in DIRS.items():
                    delta = alpha_t[:, None] * r_typ * u[None, :]
                    def inj(mod, inp, out):
                        x = out[0] if isinstance(out, tuple) else out
                        x = x.clone(); x[:, -1, :] += delta
                        return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
                    h = layers[L].register_forward_hook(inj)
                    z = model(ids.repeat(len(ALPHA), 1)).logits[:, -1].float()
                    h.remove()
                    lp = torch.log_softmax(z, -1); p = lp.exp()
                    H = -(p * lp).sum(-1)
                    kl = (p[0] * (lp[0] - lp)).sum(-1)
                    top1 = (z.argmax(-1) == z[0].argmax()).tolist()
                    q = torch.log_softmax(z[0][None, :] / TEMPS[:, None], -1)
                    tf = []
                    for b in range(len(ALPHA)):
                        k_T = (p[b] * (p[b].clamp_min(1e-30).log() - q)).sum(-1)
                        j = int(k_T.argmin()); tf.append((float(k_T[j]), float(TEMPS[j])))
                    Hn, kln = H.cpu().numpy(), kl.cpu().numpy()
                    ga = np.gradient(Hn, np.log(np.maximum(ALPHA, 1e-3)))
                    gk = np.gradient(kln, np.log(np.maximum(ALPHA, 1e-3)))
                    absorb.append(dict(prompt=pname, layer=L, dir=dname, r_typ=round(r_typ, 2), alpha=ALPHA.round(4).tolist(),
                                       H=[round(float(v), 4) for v in Hn], KL=[round(float(v), 4) for v in kln], top1=top1,
                                       temp_T=[round(t[1], 3) for t in tf], temp_resid_KL=[round(t[0], 4) for t in tf],
                                       p_foil=[round(float(v), 5) for v in p[:, foil_id].cpu()],
                                       edge_H=float(ALPHA[1:][np.argmax(ga[1:])]), edge_KL=float(ALPHA[1:][np.argmax(gk[1:])]),
                                       drift_KL=float((torch.softmax(z_solo, -1) * (torch.log_softmax(z_solo, -1) - lp[0])).sum())))
            print(f'{LABEL} {pname} done at {time.time()-t0:.0f}s', flush=True)
    with open(OUT / f'{LABEL}.json', 'w') as f:
        json.dump(dict(native=native, absorb=absorb, foil_token=' banana'), f, indent=1)
    del model, cap; gc.collect()
    if DEV == 'cuda': torch.cuda.empty_cache()
print('beamtime over', flush=True)
