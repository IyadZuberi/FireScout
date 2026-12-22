import os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ['FIRESCOUT_MODEL'] = 'local'
import numpy as np, torch
import web

s = web.Sim(seed=11)
b = s.w.b
t0 = time.time()
while b.model._loading:
    time.sleep(0.5)
print('model load s', round(time.time() - t0, 1), 'err', b.model.load_error, flush=True)
start = time.time()
i = 0
while time.time() - start < 90:
    s.tick()
    if i % 5 == 0:
        s.render_feeds()
    i += 1
    time.sleep(0.005)
cards = [c for c in b.cards if c.kind == 'MODEL']
ms = [float(c.trigger.split()[-1][:-2]) for c in cards if c.rule == 'model-goal']
print('sim t', round(b.t, 1), 'mode', b.mode, 'calls', b.model.calls, 'goals', len(ms), 'fallback cards', sum(c.rule == 'fallback=rules' for c in cards), 'fallbacks', b.fallbacks, flush=True)
if ms:
    print('model ms p50/p95', round(np.percentile(ms, 50)), round(np.percentile(ms, 95)), flush=True)
for c in cards[:8]:
    print(str(c)[:230], flush=True)
lat = list(s.w.lat)
print('brain tick ms p50/p95', round(np.percentile(lat, 50), 1), round(np.percentile(lat, 95), 1), flush=True)
print('peak VRAM MB', round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
free, total = torch.cuda.mem_get_info()
print('GPU used MB (driver)', round((total - free) / 2**20), 'of', round(total / 2**20), flush=True)
os._exit(0)
