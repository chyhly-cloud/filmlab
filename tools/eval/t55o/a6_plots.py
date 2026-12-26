"""Step 2c: NPS ratio real / model vs frequency (cycles/px and cycles/mm on the film), Tri-X / HP5+ (by JPEG class) and Portra 400
per channel. Absolute ratio and shape ratio (each NPS / its own power in 0.06-0.25 c/px)."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from an import *

PITCH_MM = 56.0 / 2796          # RPL 645 output pixel on the film (mm)
meta = json.load(open(OUT / "real" / "jpeg_meta.json"))
FC = est.FC; OK = slice(1, 16)
BAND = (FC >= 0.06) & (FC <= 0.25)
BINS = [(100, 140), (140, 180), (180, 205), (205, 235)]

def model_colour(ch, tag):
    z = np.load(OUT / "m_colour_portra400.npz")
    return [Set(z["keys"], z[f"{tag}_{ch}_rec_{i}"], z[f"{tag}_{ch}_P2_{i}"], spec=z[f"spec_{i}"]) for i in range(int(z["n"]))]

def nearest(ms, code):
    cs = np.array([med(s["mean"]) for s in ms]); return ms[int(np.argmin(abs(cs - code)))]

def flatsel(s):
    return s.sub(s["flat"] > 0.5)

rows = []
cases = []
for film, mname in (("6_KODAK400TX", "m_grain_trix.npz"), ("7_ILFORDHP5PLUS", "m_grain_hp5.npz")):
    R = real_sel(real(film, "Yraw"), "measure")
    cls = np.array(["q1" if meta[f"{film}/{f}"]["q"]["0"][0] == 1 else "q85" for f in R.frames])[R["frame"].astype(int)]
    for c, tag in (("q1", "raw"), ("q85", "jpeg")):
        cases.append((f"{film[2:]} {c}", R.sub(cls == c), [flatsel(s) for s in model(mname, tag)]))
for ch in "RGB":
    R = real_sel(real("2_KODAKPORTRA400", ch), "measure")
    cases.append((f"KODAKPORTRA400 {ch}", R, [flatsel(s) for s in model_colour(ch, "jpeg")]))

for name, R, ms in cases:
    for lo, hi in BINS:
        m = (R["mean"] >= lo) & (R["mean"] < hi)
        if m.sum() < 30:
            continue
        b = R.sub(m); code = med(b["mean"]); s = nearest(ms, code)
        Pr, Pm = est.radial(b.P2).mean(0), est.radial(s.P2).mean(0)
        shape = (Pr / Pr[BAND].mean()) / (Pm / Pm[BAND].mean())
        rows.append(dict(case=name, bin=[lo, hi], code=code, model_code=med(s["mean"]), n=int(m.sum()),
                         amp_ratio=np.sqrt(Pr / Pm)[OK].tolist(), shape_power_ratio=shape[OK].tolist(),
                         px_over_48_real=med(b.s_px) / med(b.s48), px_over_48_model=med(s.s_px) / med(s.s48),
                         s_px_ratio=med(b.s_px) / med(s.s_px), s48_ratio=med(b.s48) / med(s.s48)))
fc = FC[OK]
json.dump(dict(fc_cyc_px=fc.tolist(), fc_cyc_mm=(fc / PITCH_MM).tolist(), rows=rows), open(OUT / "a6_nps.json", "w"), indent=1)

print("case                 bin      code  n    | px/48 real model | ratio s_px s48 | shape power ratio at f = 0.08 0.17 0.23 0.30 0.36 0.42 0.48")
for r in rows:
    sp = np.array(r["shape_power_ratio"]); pick = [1, 4, 6, 8, 10, 12, 14]
    print(f"{r['case']:20s} {r['bin'][0]}-{r['bin'][1]} {r['code']:5.1f} {r['n']:5d} | {r['px_over_48_real']:.2f} {r['px_over_48_model']:.2f} |"
          f" {r['s_px_ratio']:.2f} {r['s48_ratio']:.2f} | " + " ".join(f"{sp[i-1]:.2f}" for i in pick))

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
groups = [("Tri-X", "400TX"), ("HP5 Plus", "HP5PLUS"), ("Portra 400 (per channel)", "PORTRA400")]
for ax, (title, key) in zip(axs, groups):
    for r in rows:
        if key not in r["case"] or r["bin"][0] < 140:
            continue
        ls = "-" if ("q1" in r["case"] or "PORTRA" in r["case"]) else "--"
        ax.plot(fc, r["shape_power_ratio"], ls, lw=1.4, label=f"{r['case'].split()[-1]} code {r['bin'][0]}-{r['bin'][1]}")
    ax.axhline(1, color="k", lw=0.6); ax.set_ylim(0.5, 1.6); ax.set_xlim(0, 0.5); ax.set_title(title); ax.grid(alpha=0.3)
    ax.set_xlabel("cycles / px (RPL 645 output, 20.0 µm)")
    sec = ax.secondary_xaxis("top", functions=(lambda f: f / PITCH_MM, lambda m: m * PITCH_MM)); sec.set_xlabel("cycles / mm on film")
    ax.legend(fontsize=7, ncol=2)
axs[0].set_ylabel("NPS shape ratio real / model\n(each normalised to its 0.06–0.25 c/px power)")
fig.suptitle("T55o: radial NPS, real RPL flat tiles vs silvergrain (same estimator; q1 frames vs model, q85 frames (dashed) vs model through the same JPEG table)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "sheets" / "t55o_nps_shape_ratio.png", dpi=130)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for ax, (title, key) in zip(axs, groups):
    for r in rows:
        if key not in r["case"]:
            continue
        ls = "-" if ("q1" in r["case"] or "PORTRA" in r["case"]) else "--"
        ax.plot(fc, r["amp_ratio"], ls, lw=1.4, label=f"{r['case'].split()[-1]} code {r['bin'][0]}-{r['bin'][1]}")
    ax.axhline(1, color="k", lw=0.6); ax.set_ylim(0.6, 2.4); ax.set_xlim(0, 0.5); ax.set_title(title); ax.grid(alpha=0.3)
    ax.set_xlabel("cycles / px"); sec = ax.secondary_xaxis("top", functions=(lambda f: f / PITCH_MM, lambda m: m * PITCH_MM)); sec.set_xlabel("cycles / mm on film")
    ax.legend(fontsize=7, ncol=2)
axs[0].set_ylabel("sqrt(NPS real / NPS model)\n(amplitude ratio at matched code)")
fig.suptitle("T55o: amplitude ratio vs frequency at matched code (grain-mode model, T55n construction)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "sheets" / "t55o_nps_amplitude_ratio.png", dpi=130)
