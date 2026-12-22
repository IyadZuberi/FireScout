"""usage: sweep.py run SPEED START COUNT | sum"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np
import eval as E

os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
OUT = os.path.join(HERE, 'runs', 'sweep.jsonl')

if __name__ == '__main__':
    if sys.argv[1] == 'sum':
        rows = [json.loads(l) for l in open(OUT)]
        for sp in sorted({r['speed'] for r in rows}):
            rs = [r for r in rows if r['speed'] == sp]
            tot = sum(r['total_casualties'] for r in rs); f = sum(r['found'] for r in rs)
            print(f"SPEED {sp}: floors {len(rs)} recall {f}/{tot} = {f / max(1, tot):.0%} | false pins {sum(r['false_pins'] for r in rs)} | "
                  f"possible {sum(r['possible'] for r in rs)} | breaches {sum(r['heat_breaches'] for r in rs)} | guard_stops {sum(r['guard_stops'] for r in rs)} | "
                  f"scanned {np.mean([r['scanned_pct'] for r in rs]):.0f}%")
        sys.exit()
    _, _, sp, start, count = sys.argv[:5]
    for s in range(int(start), int(start) + int(count)):
        r = E.run_episode(s, 180.0, params=None if float(sp) == 0.4 else {'SPEED': float(sp)})
        r.pop('rows', None); r['speed'] = float(sp)
        with open(OUT, 'a') as fh:
            fh.write(json.dumps(r) + '\n')
    os._exit(0)
