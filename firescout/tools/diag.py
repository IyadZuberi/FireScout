import math, os, sys, collections
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import mujoco, numpy as np
import brain as B, drive, scene, sensors, eval as E

res = collections.Counter()
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    L = scene.generate_layout(seed)
    m, d = scene.load(L)
    drv = drive.Drive(m, d)
    s = sensors.Sensors(m, d, L, seed=seed, render_rgb=False)
    b = B.Brain(L.width, L.height, L.start, feedback_path=os.devnull)
    cas = [(t.xy, t) for t in L.things if t.kind == 'casualty']
    cmd = B.Command(0, 0, 0)
    steps = int(round(E.DT / m.opt.timestep))
    first_seen = {}
    while d.time < 180:
        o = s.observe(cmd.want_breath_xy)
        cmd = b.step(o)
        for k, (xy, t) in enumerate(cas):
            if k not in first_seen and any(math.dist(tr.xy, xy) <= E.FOUND_M for tr in b.tracker.tracks if tr.kind == 'warm'):
                first_seen[k] = d.time
        drv.set(*drive.to_body(cmd, s._yaw()))
        for _ in range(steps):
            drv.step()
    for k, (xy, t) in enumerate(cas):
        trs = [tr for tr in b.tracker.tracks if tr.kind == 'warm' and math.dist(tr.xy, xy) <= E.FOUND_M]
        cell = b.grid.to_cell(*xy)
        if any(tr.state == 'pinned' for tr in trs):
            why = 'FOUND'
        elif trs:
            tr = max(trs, key=lambda x: len(x.hits))
            why = f'tracked-not-pinned state={tr.state} conf={tr.conf:.2f} breath={tr.breath} n={tr.breath_n} tries={tr.verify_tries} awake={t.awake} breathing={t.breathing}'
        elif b.grid.scanned[cell]:
            why = 'scanned-but-no-track(blob missed)'
        else:
            why = f'never-scanned (explored {100 * (b.grid.scanned & (b.grid.occ == 0)).sum() / max(1, (b.grid.occ == 0).sum()):.0f}%) mode={b.mode}'
        res[why.split(' ')[0] if not why.startswith('tracked') else 'tracked-not-pinned:' + trs[0].state if trs else why] += 1
        print(seed, k, why, flush=True)
print(dict(res))
os._exit(0)
