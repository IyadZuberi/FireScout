"""Train the person detector on simulated missions. Uses ONLY tuning floors (splits.json), split again by floor:
seeds 1100-1179 to fit, 1180-1199 to pick the epoch. Seeds 1000-1099 stay out so closed-loop checks are not on training floors.

  modal deploy modal_jobs.py
  python train_detector.py collect        # missions on Modal -> runs/detector_data__<code>.jsonl
  python train_detector.py fit            # -> detector_net.json (needs torch, seconds on CPU)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

import detector
import harness as H

HERE = os.path.dirname(os.path.abspath(__file__))
FIT, VAL = range(1100, 1180), range(1180, 1200)


def collect() -> None:
    import modal
    fn = modal.Function.from_name('firescout-offline', 'detector_rows')
    preset = dict(H.floors('tune'))
    # each floor is flown with several people so positives are not rare; two starts of the random sensor stream
    jobs = [(s, preset[s], n, H.code_version()) for s in (*FIT, *VAL) for n in (2, 4)]
    out = os.path.join(H.RUNS, f'detector_data__{H.code_version()}.jsonl')
    n = 0
    with open(out, 'w', encoding='utf-8') as fh:
        for r in fn.map(jobs, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                print('FAILED', repr(r)[:200])
                continue
            for row in r:
                fh.write(json.dumps(row) + '\n')
                n += 1
    print(f'{n} rows from {len(jobs)} missions -> {out}')


def auc(score, y) -> float:
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    p = y == 1
    return float((rank[p].sum() - p.sum() * (p.sum() + 1) / 2) / max(1, p.sum() * (~p).sum()))


def fit(path: str | None = None) -> None:
    import torch
    path = path or max(glob.glob(os.path.join(H.RUNS, 'detector_data__*.jsonl')), key=os.path.getmtime)
    rows = [json.loads(line) for line in open(path, encoding='utf-8')]
    X = np.array([r['f'] for r in rows], np.float32)
    y = np.array([r['y'] for r in rows], np.float32)
    seed = np.array([r['seed'] for r in rows])
    # every track counts once however long it was watched
    key = np.array([f"{r['seed']}-{r['n']}-{r['id']}" for r in rows])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = (1.0 / cnt[inv]).astype(np.float32)
    tr, va = seed < VAL.start, seed >= VAL.start
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
    Z = np.clip((X - mu) / sd, -5, 5)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 24), torch.nn.Tanh(), torch.nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    T = lambda a: torch.tensor(a)
    loss = lambda m: (torch.nn.functional.binary_cross_entropy_with_logits(net(T(Z[m]))[:, 0], T(y[m]), reduction='none')
                      * T(w[m])).sum() / float(w[m].sum())
    best, state = 1e9, None
    for epoch in range(1500):
        opt.zero_grad()
        l = loss(tr)
        l.backward()
        opt.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                v = float(loss(va))
            if v < best:
                best, state, at = v, {k: t.clone() for k, t in net.state_dict().items()}, epoch
    net.load_state_dict(state)
    with torch.no_grad():
        s = net(T(Z))[:, 0].numpy()
    print(f'{len(rows)} rows, {len(cnt)} tracks, {y.mean():.1%} person rows; best epoch {at}, val loss {best:.3f}')
    for name, m in (('fit', tr), ('validation', va)):
        p = 1 / (1 + np.exp(-s[m]))
        print(f'{name}: AUC {auc(s[m], y[m]):.3f} | at p>=0.4 recall {(p[y[m] == 1] >= .4).mean():.1%}, '
              f'false alarm {(p[y[m] == 0] >= .4).mean():.1%}')
    if 'old' in rows[0]:
        old = np.array([r['old'] for r in rows])
        print(f'hand-set detector on the same validation rows: AUC {auc(old[va], y[va]):.3f} | at p>=0.4 recall '
              f'{(old[va][y[va] == 1] >= .4).mean():.1%}, false alarm {(old[va][y[va] == 0] >= .4).mean():.1%}')
    d = {'features': list(detector.FEATURES), 'mu': mu.round(5).tolist(), 'sd': sd.round(5).tolist(),
         'W1': state['0.weight'].T.numpy().round(5).tolist(), 'b1': state['0.bias'].numpy().round(5).tolist(),
         'W2': state['2.weight'][0].numpy().round(5).tolist(), 'b2': round(float(state['2.bias'][0]), 5),
         'source': f'trained on {len(cnt)} simulated tracks, tuning floors {FIT.start}-{VAL.stop - 1}'}
    with open(os.path.join(HERE, 'detector_net.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(d, fh)
    print('wrote detector_net.json')


if __name__ == '__main__':
    collect() if sys.argv[1] == 'collect' else fit(*sys.argv[2:])
