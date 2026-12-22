"""Learned person detector: a small neural network that scores a warm thermal track (person or not).

Trained offline on simulated missions (train_detector.py), run on the robot in plain numpy. It never sees ground truth
and never confirms anyone: a PIN still needs the separate radar breathing check.
"""
from __future__ import annotations

import json
import math

import numpy as np

FEATURES = ('temp', 'temp_spread', 'contrast', 'width', 'height', 'log_aspect', 'bottom_z', 'range', 'fire_dist',
            'fire_heat', 'temp_slope', 'hit_ratio', 'fill', 'depth_ok', 'voice')
BREATH_GAIN, BREATH_MID = 6.0, 0.35      # log-odds added per unit of measured breathing signal


def features(tr, fires) -> np.ndarray:
    """What the robot itself knows about a track. `fires` = fire seats on its own map."""
    d = min((math.dist(tr.xy, f[:2]) for f in fires), default=9.0)
    heat = sum((f[2] - 20.0) * 0.25 * math.exp(-math.dist(tr.xy, f[:2]) / 0.5) for f in fires)
    w, h = max(tr.width_now, 0.02), max(tr.height_now, 0.02)
    return np.array([
        (tr.temp_now - 34.0) / 10.0, tr.spread / 5.0, tr.contrast / 10.0, w, h, math.log(w / h), tr.bottom_z,
        tr.range_m / 4.0, min(d, 9.0) / 4.0, min(heat, 100.0) / 20.0, float(np.clip(tr.slope, -2, 2)),
        (sum(tr.hits) / len(tr.hits)) if tr.hits else 0.0, tr.fill, tr.depth_ok, 1.0 if tr.responsive else 0.0])


class Net:
    """One hidden layer, tanh. 15 inputs, 24 hidden units: 409 parameters, microseconds on any CPU."""

    def __init__(self, path: str):
        with open(path, encoding='utf-8') as fh:
            d = json.load(fh)
        if tuple(d['features']) != FEATURES:
            raise ValueError('detector weights were trained on different features')
        self.mu, self.sd, self.W1, self.b1, self.W2, self.b2 = (np.array(d[k], float) for k in
                                                               ('mu', 'sd', 'W1', 'b1', 'W2', 'b2'))
        self.source = d.get('source', 'trained')

    def logit(self, f: np.ndarray) -> float:
        z = np.clip((f - self.mu) / self.sd, -5, 5)
        return float(np.tanh(z @ self.W1 + self.b1) @ self.W2 + self.b2)
