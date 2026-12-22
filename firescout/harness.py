"""Paired evaluation harness. Variants run on the SAME frozen floors (splits.json); results are compared with a
floor-clustered bootstrap (casualties on one floor share a coverage outcome, so floors are the unit, not casualties).

  python harness.py run rules tune --limit 20 --workers 2     # resumable: finished seeds are skipped
  python harness.py report rules tune
  python harness.py compare rules other test_in_distribution
Outputs: runs/<variant>__<split>__<code hash>.jsonl (gitignored); FS_CODE=<hash> reads older results. Every reported number must come from these files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from multiprocessing import Pool

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # one thread per worker process: parallelism is over floors

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')
T_MAX = 180.0

# variant name -> kwargs for eval.run_episode. Add variants here; never edit a variant after it has been reported.
VARIANTS: dict[str, dict] = {
    'rules': {},   # current rule planner, no model layer
    'agent': {'model': 'local'},   # Qwen3-VL-2B chooses the next goal; rules carry it out
    'hand_detector': {'net': False},   # ablation: hand-set person score instead of the trained one
    'no_slam': {'slam': False},   # ablation: raw wheel + gyro odometry
}


def load_splits() -> dict:
    with open(os.path.join(HERE, 'splits.json'), encoding='utf-8') as fh:
        return json.load(fh)


def floors(split: str) -> list[tuple[int, str]]:
    sp = load_splits()
    s = sp[split]
    lo, hi = s['seeds']
    pre = s['presets']
    return [(seed, pre[seed % len(pre)]) for seed in range(lo, hi + 1)]


CODE = ('scene.py', 'world.py', 'drive.py', 'sensors.py', 'rig.py', 'brain.py', 'detector.py', 'eval.py',
        'splits.json', 'detector_net.json', 'model_client.py', 'semantic_policy.py', 'policy_config.json')


def code_version() -> str:
    """Hash of everything that can change a result. Rows from different code never share a file."""
    h = hashlib.sha256()
    for f in CODE:
        if not os.path.exists(os.path.join(HERE, f)):
            continue
        with open(os.path.join(HERE, f), 'rb') as fh:
            h.update(fh.read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:8]


def path(variant: str, split: str) -> str:
    os.makedirs(RUNS, exist_ok=True)
    return os.path.join(RUNS, f'{variant}__{split}__{os.environ.get("FS_CODE") or code_version()}.jsonl')


def read(variant: str, split: str) -> list[dict]:
    p = path(variant, split)
    if not os.path.exists(p):
        return []
    rows = {}
    with open(p, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r['seed']] = r
    return [rows[k] for k in sorted(rows)]


def _one(args):
    variant, seed, preset, n_cas = args
    import cv2
    import eval as E
    cv2.setNumThreads(1)
    kw = dict(VARIANTS[variant])
    r = E.run_episode(seed, T_MAX, preset=preset, n_casualties=n_cas, **kw)
    r.pop('rows', None)
    r['variant'] = variant
    return r


def run(variant: str, split: str, workers: int = 2, limit: int | None = None, modal: bool = False) -> None:
    sp = load_splits()
    todo = floors(split)
    done = {r['seed'] for r in read(variant, split)}
    todo = [(s, p) for s, p in todo if s not in done]
    if limit is not None:
        todo = todo[:limit]
    if modal:      # same code (hash checked), more machines; offline evaluation only, never the robot's decisions
        import modal as M
        gpu = VARIANTS[variant].get('model') == 'local'
        fn = M.Function.from_name('firescout-agent' if gpu else 'firescout-offline', 'agent_floor' if gpu else 'harness_floor')
        jobs = [(variant, s, p, sp['n_casualties_eval'], code_version()) for s, p in todo]
        with open(path(variant, split), 'a', encoding='utf-8') as fh:
            for r in fn.map(jobs, order_outputs=False, return_exceptions=True):
                if isinstance(r, Exception):
                    print('  FAILED', repr(r)[:300], flush=True)
                    continue
                fh.write(json.dumps(r) + '\n')
        print(f'{variant} on {split}: {len(read(variant, split))}/{len(floors(split) if limit is None else todo)} floors', flush=True)
        return
    print(f'{variant} on {split}: {len(done)} done, {len(todo)} to run, workers={workers}', flush=True)
    jobs = [(variant, s, p, sp['n_casualties_eval']) for s, p in todo]
    with Pool(workers) as pool, open(path(variant, split), 'a', encoding='utf-8') as fh:
        for r in pool.imap_unordered(_one, jobs):
            fh.write(json.dumps(r, default=float) + '\n')
            fh.flush()
            print(f"  seed {r['seed']} {r['preset']}: found {r['found']}/{r['total_casualties']} "
                  f"false {r['false_pins']} scanned {r['scanned_pct']}%", flush=True)


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def cluster_boot(found: np.ndarray, total: np.ndarray, B: int = 10000, seed: int = 0):
    """Recall = sum(found)/sum(total) with floors resampled. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(found)
    idx = rng.integers(0, n, (B, n))
    rec = found[idx].sum(1) / np.maximum(1, total[idx].sum(1))
    return float(found.sum() / max(1, total.sum())), float(np.percentile(rec, 2.5)), float(np.percentile(rec, 97.5))


def paired_boot(fa, ta, fb, tb, B: int = 10000, seed: int = 0):
    """Recall(b) - recall(a) over the same floors, floors resampled. Returns (diff, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    n = len(fa)
    idx = rng.integers(0, n, (B, n))
    d = fb[idx].sum(1) / np.maximum(1, tb[idx].sum(1)) - fa[idx].sum(1) / np.maximum(1, ta[idx].sum(1))
    point = fb.sum() / max(1, tb.sum()) - fa.sum() / max(1, ta.sum())
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(point), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(1.0, p))


def mde(fa, ta, fb, tb) -> float:
    """Minimum detectable recall difference (80% power, alpha 0.05) for this many floors, from the observed
    per-floor spread of the paired difference. Use on a pilot to size the final run."""
    n = len(fa)
    per = (fb - fa) - (fb.sum() / max(1, tb.sum()) - fa.sum() / max(1, ta.sum())) * ta
    sd = float(np.std(per, ddof=1)) if n > 1 else float('nan')
    return 2.8 * sd / math.sqrt(n) / (ta.sum() / n)


def arrays(rows: list[dict]):
    f = np.array([r['found'] for r in rows], float)
    t = np.array([r['total_casualties'] for r in rows], float)
    return f, t


def report(variant: str, split: str) -> str:
    rows = read(variant, split)
    if not rows:
        return f'{variant}/{split}: no rows'
    f, t = arrays(rows)
    rec, lo, hi = cluster_boot(f, t)
    fp = sum(r['false_pins'] for r in rows)
    pins = f.sum() + fp
    plo, phi = wilson(int(f.sum()), int(pins))
    tf = [r['t_first_casualty'] for r in rows if r['t_first_casualty'] is not None]
    return (f"{variant} on {split}: {len(rows)} floors, {int(t.sum())} casualties | recall {int(f.sum())}/{int(t.sum())} = "
            f"{rec:.1%} (floor-bootstrap 95% CI {lo:.1%}-{hi:.1%}) | precision {int(f.sum())}/{int(pins)} = "
            f"{f.sum() / max(1, pins):.1%} (Wilson {plo:.1%}-{phi:.1%}) | scanned mean "
            f"{np.mean([r['scanned_pct'] for r in rows]):.1f}% | pose error mean "
            f"{np.mean([r.get('pose_err_mean_m') or 0 for r in rows]):.2f} m, worst {max(r.get('pose_err_max_m') or 0 for r in rows):.2f} m | t_first median {np.median(tf) if tf else None} "
            f"({len(tf)} floors) | hottest robot {max(r.get('max_self_c') or 0 for r in rows):.0f} C, over 80 C on "
            f"{sum((r.get('max_self_c') or 0) > 80 for r in rows)} floors | breaches {sum(r['heat_breaches'] for r in rows)} | "
            f"never-clear violations {sum(not r['never_clear'] for r in rows)}")


def compare(a: str, b: str, split: str) -> str:
    ra = {r['seed']: r for r in read(a, split)}
    rb = {r['seed']: r for r in read(b, split)}
    seeds = sorted(set(ra) & set(rb))
    if not seeds:
        return 'no common floors'
    fa, ta = arrays([ra[s] for s in seeds])
    fb, tb = arrays([rb[s] for s in seeds])
    d, lo, hi, p = paired_boot(fa, ta, fb, tb)
    disc_b = int(((fb > fa)).sum())
    disc_a = int(((fa > fb)).sum())
    return (f'{b} minus {a} on {split}: {len(seeds)} paired floors | recall diff {d:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}, '
            f'p={p:.3f}) | floors where {b} better {disc_b}, {a} better {disc_a} | MDE at this N {mde(fa, ta, fb, tb):.1%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('variant'); r.add_argument('split')
    r.add_argument('--workers', type=int, default=2); r.add_argument('--limit', type=int)
    r.add_argument('--modal', action='store_true', help='needs: modal deploy modal_jobs.py')
    p = sub.add_parser('report'); p.add_argument('variant'); p.add_argument('split')
    c = sub.add_parser('compare'); c.add_argument('a'); c.add_argument('b'); c.add_argument('split')
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    if a.cmd == 'run':
        run(a.variant, a.split, a.workers, a.limit, a.modal)
    elif a.cmd == 'report':
        print(report(a.variant, a.split))
    else:
        print(compare(a.a, a.b, a.split))
