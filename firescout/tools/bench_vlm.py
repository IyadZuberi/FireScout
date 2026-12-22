import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np
import torch

import web
from model_client import LocalVLMClient
import semantic_policy as SP

cfg = SP.load_config()
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))

# sim + renderers up first, so VRAM is measured with MuJoCo GL contexts alive
os.environ['FIRESCOUT_MODEL'] = 'off'
s = web.Sim(seed=11)
for i in range(60):
    s.tick()
    if i % 10 == 0:
        s.render_feeds()
img = s.w.b.model_image
print('frame', None if img is None else img.shape)

t0 = time.time()
c = LocalVLMClient(cfg['model'], 60.0)
while c._loading:
    time.sleep(0.5)
print('load s', round(time.time() - t0, 1), 'err', c.load_error)
print('vram after load MB', round(torch.cuda.memory_allocated() / 2**20))

summary = {'t': 12.0, 'mode': 'EXPLORE', 'radio': True, 'scanned_pct': 30, 'voice': None, 'options': [
    {'id': 'track#1', 'kind': 'track', 'xy': [4.2, 3.1], 'temp_c': 35.8, 'conf': 0.71, 'breath': None, 'size_m': [1.6, 0.4], 'dist_m': 3.0},
    {'id': 'track#2', 'kind': 'track', 'xy': [7.0, 5.0], 'temp_c': 55.0, 'conf': 0.45, 'breath': None, 'size_m': [1.0, 0.1], 'dist_m': 6.1},
    {'id': 'F1', 'kind': 'frontier', 'xy': [9.0, 2.0], 'path_m': 7.0}]}
opts = {o['id']: tuple(o['xy']) for o in summary['options']}
ms, ok = [], 0
torch.cuda.reset_peak_memory_stats()
for k in range(6):
    t1 = time.time()
    txt = c._infer(summary, img)
    ms.append((time.time() - t1) * 1000)
    g, why = SP.parse(txt, opts, 0, 0.0, cfg)
    ok += g is not None
    if k < 2:
        print('reply:', txt.strip()[:300], '| parse:', why or g.name)
print('latency ms', [round(m) for m in ms], 'valid', ok, '/ 6')
print('peak VRAM MB', round(torch.cuda.max_memory_allocated() / 2**20))
free, total = torch.cuda.mem_get_info()
print('GPU used MB (driver)', round((total - free) / 2**20), 'of', round(total / 2**20))
os._exit(0)
