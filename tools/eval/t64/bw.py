"""T64: 黑白片 (含滤镜) 与其他彩色片在日光下的层曝光误差, 现行 (重建光谱) → 实测光谱训练。python3 bw.py spectra.npz"""
import sys, warnings
import numpy as np
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from filmlab import engine as E, film, generation, lights, spectral
from filmlab.recipes import recipe
Z = np.load(sys.argv[1]); R = np.concatenate([Z["it8"], Z["ces"], Z["paper"]]); generation.use("t62_bw")
for fk in ("kodak_trix_400", "kodak_trix_400+w25", "kodak_trix_400+w8", "kodak_trix_400+w47", "ilford_hp5_plus", "fuji_acros_100", "fuji_acros_100+w25", "fujifilm_velvia_100", "fujifilm_provia_100f", "kodak_ektar_100", "kodak_gold_200", "fujifilm_pro_400h"):
    try: kw = recipe(fk)
    except Exception as ex: print(fk, "跳过", ex); continue
    eng = E.Engine(E.Params(**{**kw, "roll": None, "scene_lights": None, "scene_illuminant": "D55", "timing": "gray", "grain": 0})); st, flt = eng.e.stock, eng.p.lens_filter; o = []
    for ill in ("D50", "D55", "D65", "D75"):
        L = spectral.illuminant(ill); L = L / (lights.camera_rgb(L) @ np.array([.2126, .7152, .0722])); y = R * L * film._filt(flt) @ 10.0 ** st.log_sensitivity; rgb = lights.camera_rgb(R * L)
        for m in ("spectral", "measured"):
            f = film.exposure_response(st, ill, flt, m); w = f(lights.camera_rgb(L)[None])[0]; e = np.log10(np.maximum(f(rgb), 1e-9)) - np.log10(y); e -= np.log10(w) - np.log10(L * film._filt(flt) @ 10.0 ** st.log_sensitivity); o.append((m, np.sqrt((np.clip(e, -2, 2) ** 2).mean(0)), np.quantile(abs(e), .98, 0)))
    a, b = ([np.mean([x[i] for x in o if x[0] == m], 0) for i in (1, 2)] for m in ("spectral", "measured")); r = lambda v: np.round(v[:1] if np.allclose(v, v[0]) else v, 3)
    print(f"{fk:24s} logH RMS {r(a[0])} → {r(b[0])}   98% {r(a[1])} → {r(b[1])}")
