"""Offline evaluation of the on-board AI planner (Qwen3-VL-2B) on Modal GPUs. Evaluation only: on the robot the same model
runs locally. The sim is paced to real time here, so model latency costs mission time exactly as it would live.

  modal deploy modal_agent.py
  python harness.py run agent tune --limit 40 --modal
"""
from __future__ import annotations

import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = 'Qwen/Qwen3-VL-2B-Instruct'


def fetch():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL)


image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('libosmesa6', 'libgl1', 'libglib2.0-0')
         .pip_install('mujoco==4.0.0', 'numpy==2.5.4', 'opencv-python-headless==5.0.0.93', 'torch==2.11.0',
                      'torchvision==0.26.0', 'transformers==5.22.2', 'accelerate==1.15.0', 'pillow==13.0.0')
         .run_function(fetch)
         .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa', 'HF_HUB_OFFLINE': '1'})
         .add_local_dir(HERE, '/root/firescout', ignore=['web', '__pycache__', '*.rrd', '*.jsonl', 'assets/audio', 'runs',
                                                         '.pytest_cache']))
app = modal.App('firescout-agent', image=image)


@app.function(gpu='L4', cpu=2, memory=8192, timeout=1200, max_containers=10)
def agent_floor(job) -> dict:
    import json
    import sys
    sys.path.insert(0, '/root/firescout')
    import harness as H
    *args, code = job
    if H.code_version() != code:
        raise RuntimeError('deployed code differs from local: run modal deploy modal_agent.py')
    return json.loads(json.dumps(H._one(tuple(args)), default=float))
