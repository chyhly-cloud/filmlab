"""Step 2b: JPEG quantisation in the RPL B&W files, from the DCT lattice of the decoded luma (8x8 grid of the file).
Per DCT frequency (v,u): decoded variance and the ML Gaussian variance before quantisation (k = round(F/q); P(k) = Phi((k+.5)q/s) -
Phi((k-.5)q/s)). Validated on model patches that were JPEG-encoded here with the same table (their pre-JPEG DCT is known)."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
from an import *

meta = json.load(open(OUT / "real" / "jpeg_meta.json"))
QY = np.array([2, 2, 3, 4, 5, 6, 8, 11, 2, 2, 2, 4, 5, 7, 9, 11, 3, 2, 3, 5, 7, 9, 11, 12, 4, 4, 5, 7, 9, 11, 12, 12, 5, 5, 7, 9, 11, 12, 12, 12,
               6, 7, 9, 11, 12, 12, 12, 12, 8, 9, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12, 12, 12, 12, 12], float)
vv, uu = np.divmod(np.arange(64), 8)
FR = np.hypot(vv, uu) / 16.0          # DCT basis (v,u) ~ spatial frequency sqrt(u^2+v^2)/16 cycles/px
USE = (vv + uu) >= 2                  # (0,0), (0,1), (1,0) carry the tile mean / scene gradient

def ml_var(F, q):
    k = np.round(F / q)
    ks, cnt = np.unique(k, return_counts=True)
    def nll(ls):
        s = np.exp(ls)
        p = ndtr((ks + 0.5) * q / s) - ndtr((ks - 0.5) * q / s)
        return -np.sum(cnt * np.log(np.maximum(p, 1e-300)))
    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(200)), method="bounded")
    return float(np.exp(2 * r.x))

def per_coeff(dct, q):
    """dct (N, 16, 64) -> decoded var (64), ML pre-quant var (64), lattice score (fraction within q/4 of the lattice)."""
    F = dct.reshape(-1, 64)
    dec = (F ** 2).mean(0)
    ml = np.array([ml_var(F[:, i], q[i]) if USE[i] else np.nan for i in range(64)])
    lat = np.mean(np.abs(F / q - np.round(F / q)) < 0.25, 0)
    return dec, ml, lat

res = {}
# --- validation on the model (Tri-X grain-mode patches, encoded with the RPL table here)
mr, mj = model("m_grain_trix.npz", "raw"), model("m_grain_trix.npz", "jpeg")
print("model validation: code | var ratio decoded/pre (mean over v+u>=2) | ML/pre | per band f<0.2, 0.2-0.35, >0.35 (decoded/pre ; ML/pre)")
val = []
for a, b in zip(mr, mj):
    code = med(a["mean"])
    if code < 100:
        continue
    pre = (a.dct.reshape(-1, 64) ** 2).mean(0)
    dec, ml, lat = per_coeff(b.dct, QY)
    bands = [(FR < 0.2), (FR >= 0.2) & (FR < 0.35), (FR >= 0.35)]
    rd = [float(np.mean(dec[USE & m] / pre[USE & m])) for m in bands]; rm = [float(np.mean(ml[USE & m] / pre[USE & m])) for m in bands]
    val.append(dict(code=code, dec_over_pre=rd, ml_over_pre=rm, lattice=float(lat[USE].mean())))
    print(f"  {code:5.1f} | " + " ".join(f"{x:.3f}" for x in rd) + " ; " + " ".join(f"{x:.3f}" for x in rm) + f"  lattice {lat[USE].mean():.2f}")
res["model_validation"] = val

# --- real: per film, per class, per code bin
BINS = [(100, 140), (140, 180), (180, 205), (205, 235)]
for film in ("6_KODAK400TX", "7_ILFORDHP5PLUS"):
    R = real_sel(real(film, "Yraw"), "measure")
    for cls in ("q85", "q1"):
        fr_idx = [i for i, f in enumerate(R.frames) if (meta[f"{film}/{f}"]["q"]["0"][0] == 1) == (cls == "q1")]
        q = np.array(meta[f"{film}/{R.frames[fr_idx[0]]}"]["q"]["0"], float)
        for lo, hi in BINS:
            m = np.isin(R["frame"], fr_idx) & (R["mean"] >= lo) & (R["mean"] < hi)
            if m.sum() < 30:
                continue
            b = R.sub(m)
            dec, ml, lat = per_coeff(b.dct, q)
            bands = [(FR < 0.2), (FR >= 0.2) & (FR < 0.35), (FR >= 0.35)]
            r = [float(np.nanmean(dec[USE & mm] / ml[USE & mm])) for mm in bands]
            frac0 = [float(np.mean(np.round(b.dct.reshape(-1, 64)[:, USE & mm] / q[USE & mm]) == 0)) for mm in bands]
            row = dict(film=film, cls=cls, bin=[lo, hi], code=med(b["mean"]), n=int(m.sum()), lattice=float(lat[USE].mean()),
                       dec_over_ml=r, frac_zero=frac0, dec=dec.tolist(), ml=ml.tolist(), q=q.tolist())
            res.setdefault("real", []).append(row)
            print(f"{film[:8]} {cls:3s} {lo}-{hi} n={m.sum():4d} lattice {lat[USE].mean():.2f} | decoded/ML-pre by band " +
                  " ".join(f"{x:.3f}" for x in r) + " | zero-coef frac " + " ".join(f"{x:.2f}" for x in frac0))
json.dump(res, open(OUT / "a4_jpeg.json", "w"), indent=1)
