"""T64: 实测反射光谱集 (不入库, 从 Zenodo 下载) → npz。python3 -I spectra.py 目录 输出.npz
训练: Munsell 哑光 1269 (zenodo 3269912), 森林叶片 1056 取 60 (3269920)。检验: Agfa IT8.7/2 289 (3269926, 相纸染料), CIE 2017 的 99 种实物 (colour 自带)。"""
import sys
import numpy as np, scipy.io as sio
d, out = sys.argv[1:3]; W = np.arange(380, 781, 5.0); on = lambda w, a: np.stack([np.interp(W, w, r) for r in np.asarray(a, float)])
m = on(np.arange(380, 801), sio.loadmat(f"{d}/munsell380_800_1.mat")["munsell"].T)
f = np.concatenate([on(np.arange(390, 851, 5), sio.loadmat(f"{d}/forest/{k}.mat")[k].T)[::18] for k in ("birch", "pine", "spruce")])
a = on(np.arange(400, 701, 10), sio.loadmat(f"{d}/agfait872.mat")["agfa"].T)
sc = lambda r: np.clip(r / (100.0 if np.nanmax(r) > 5 else 1.0), 1e-4, 1.2)
from colour import SpectralShape
from colour.quality.cfi2017 import load_TCS_CIE2017
c = load_TCS_CIE2017(SpectralShape(380, 780, 5)).values.T
p = np.concatenate([on(np.arange(400, 701, 10), sio.loadmat(f"{d}/paper/{k}.mat")[k].T) for k in ("newsprintsce", "papersce", "cardboardsce")])      # 第二轮盲测 (3269922, 不含镜面反射)
np.savez(out, paper=sc(p), train=np.concatenate([sc(m), sc(f)]), it8=sc(a), ces=sc(c)); print({k: (v.shape, round(float(v.min()), 4), round(float(v.max()), 3)) for k, v in np.load(out).items()})
