"""T60: 预览页的引擎 (realtime/engine.js) 与 develop() 一致 (docs/tasks/T60_REALTIME.md)。需要 node + Playwright, 否则跳过。"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

R0 = Path(__file__).resolve().parents[1]


def _browser():
    if not shutil.which("node"): return False
    return subprocess.run(["node", "-e", "require('playwright').chromium.launch().then(b=>b.close()).catch(()=>process.exit(1))"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _browser(), reason="没有 node / Playwright")
def test_page_engine_matches_develop(tmp_path):
    y, x = np.mgrid[:240, :360]; img = np.full((240, 360, 3), 14.0); rng = np.random.default_rng(4)
    for i in range(24):                                                       # 色块 (含饱和红 / 橙 / 蓝) + 几盏过曝的灯
        img[10 + 38 * (i // 6):44 + 38 * (i // 6), 10 + 58 * (i % 6):62 + 58 * (i % 6)] = rng.uniform(5, 235, 3)
    img[10:44, 10:62], img[10:44, 68:120], img[10:44, 126:178] = (180, 30, 16), (220, 130, 50), (30, 60, 190)
    for cx, cy, r in ((60, 200, 9), (180, 205, 4), (300, 195, 14)): img[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = 255
    Image.fromarray(img.astype(np.uint8)).save(tmp_path / "patches.png")
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True, capture_output=True, cwd=R0)
    films = "kodak_portra_400,kodak_trix_400"
    run("tools/realtime/bake.py", tmp_path / "data", *films.split(","))
    run("tools/realtime/compare.py", tmp_path / "data", tmp_path / "out", "--films", films, "--photos", tmp_path / "patches.png", "--size", 360, "--sets", "base,over2,push1")
    res = json.loads((tmp_path / "out/results.json").read_text()); assert len(res) == 6
    for n, r in res.items():
        assert r["de"] < 0.7 and r["p95"] < 2.5 and max(map(abs, r["bias"])) < 1.0, (n, r)
