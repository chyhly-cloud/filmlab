"""T60: 实时引擎 (realtime/engine.js, 真浏览器里的 WebGL) 与参考引擎 (filmlab.develop) 逐像素对照。
用法: python3 tools/realtime/compare.py 烘焙目录 输出目录 --films a,b --photos x.png,y.jpg [--size 512] [--sets base,over2,…]
输出: results.json (每组 ΔE00 平均 / p95 / 最大, 码值偏差) 与并排图 (左参考, 右实时)。颗粒默认关掉 (随机场不同), --sets grain 比统计量。"""
import argparse, json, subprocess, sys, warnings, zlib
from pathlib import Path
import numpy as np
from PIL import Image
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R0))
from filmlab import develop as D                                            # noqa: E402
SETS = {"base": {}, "over2": dict(over=2.0), "under1": dict(over=-1.0), "ev1": dict(ev=1.0), "push1": dict(push=1), "push2": dict(push=2),
        "half": dict(format="half"), "645": dict(format="645"), "over0.5": dict(over=0.5), "grain": dict(grain=1.0)}


def de00(a, b):
    from skimage.color import deltaE_ciede2000, rgb2lab
    return deltaE_ciede2000(rgb2lab(a), rgb2lab(b))


def main():
    p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("out"); p.add_argument("--films", required=True); p.add_argument("--photos", required=True)
    p.add_argument("--size", type=int, default=512); p.add_argument("--sets", default="base"); a = p.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); jobs, refs = [], []
    for ph in a.photos.split(","):
        stem = Path(ph).stem
        u = np.random.default_rng(zlib.crc32(stem.encode())).random(2000).tolist()
        for f in a.films.split(","):
            for s in a.sets.split(","):
                kw = dict(grain=0.0, **SETS[s]) if s != "grain" else SETS[s]; n = f"{stem}__{f.replace('@', '-')}__{s}"
                d = D.develop(ph, f, size=a.size, **kw); ref = np.clip(d.linear, 0, 1)
                ref = np.where(ref <= 0.0031308, 12.92 * ref, 1.055 * np.maximum(ref, 1e-9) ** (1 / 2.4) - 0.055)
                par = {k: v for k, v in kw.items()}; jobs.append(dict(photo=str(Path(ph).resolve()), u=u, size=a.size, film=f, par=par, out=str(out / f"{n}.px")))
                refs.append((n, ref, s))
    (out / "jobs.json").write_text(json.dumps(dict(data=str(Path(a.data).resolve()), jobs=jobs)))
    subprocess.run(["node", str(Path(__file__).with_name("run_engine.js")), str(out / "jobs.json")], check=True)
    res = {}
    for (n, ref, s), j in zip(refs, jobs):
        m = json.loads(Path(j["out"] + ".json").read_text()); rt = np.frombuffer(Path(j["out"]).read_bytes(), np.uint8).reshape(m["h"], m["w"], 4)[::-1, :, :3] / 255.0
        assert rt.shape == ref.shape, (rt.shape, ref.shape); e = de00(ref, rt); d = (rt - ref) * 255
        r = dict(de=round(float(e.mean()), 3), p95=round(float(np.percentile(e, 95)), 3), max=round(float(e.max()), 2), bias=np.round(d.mean((0, 1)), 2).tolist(), rms=round(float(np.sqrt((d ** 2).mean())), 2), ms=m["ms"], lamps=m["lamps"], day=m["day"], light=m["light"], space=m["space"])
        if s == "grain":
            from scipy.ndimage import gaussian_filter
            h = lambda v: v - gaussian_filter(v, (2, 2, 0)); r["sigma_ref"] = np.round(h(ref * 255).std((0, 1)), 2).tolist(); r["sigma_rt"] = np.round(h(rt * 255).std((0, 1)), 2).tolist()
        res[n] = r; print(n, json.dumps(r, ensure_ascii=False)); Image.fromarray(np.rint(np.concatenate([ref, rt], 1) * 255).astype(np.uint8)).save(out / f"{n}.png")
        Path(j["out"]).unlink(); Path(j["out"] + ".json").unlink()
    (out / "jobs.json").unlink(); (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
