"""usage: paired.py run MODE START COUNT TMAX   |   paired.py sum MODE..."""
import json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np
import eval as E

os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
OUT = os.path.join(HERE, 'runs', 'paired_{}.jsonl')


def summ(name):
    rows = {}
    for line in open(OUT.format(name)):
        r = json.loads(line)
        rows[r['seed']] = r
    rows = list(rows.values())
    tot = sum(r['total_casualties'] for r in rows)
    f = sum(r['found'] for r in rows)
    tf = [r['t_first_casualty'] for r in rows if r['t_first_casualty'] is not None]
    print(f"{name:6s} floors {len(rows)} | recall {f}/{tot} = {f / max(1, tot):.0%} | false pins {sum(r['false_pins'] for r in rows)} "
          f"| possible {sum(r['possible'] for r in rows)} | breaches {sum(r['heat_breaches'] for r in rows)} "
          f"| t_first median {np.median(tf) if tf else None} ({len(tf)} floors) | scanned {np.mean([r['scanned_pct'] for r in rows]):.0f}% "
          f"| model goals {sum(r['model_goals'] for r in rows)} calls {sum(r['model_calls'] for r in rows)} fallbacks {sum(r['fallbacks'] for r in rows)}")


if __name__ == '__main__':
    if sys.argv[1] == 'sum':
        for m in sys.argv[2:]:
            summ(m)
        sys.exit()
    _, _, mode, start, count, tmax = sys.argv[:6]
    for s in range(int(start), int(start) + int(count)):
        r = E.run_episode(s, float(tmax), model=mode)
        r.pop('rows', None)
        with open(OUT.format(mode), 'a') as fh:
            fh.write(json.dumps(r) + '\n')
    os._exit(0)
