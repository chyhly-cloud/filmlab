"""T55o: model patches measured with the same estimator as the real tiles (est.py).
  grain: uniform photo at photo code c (T55n / labtone construction: grain mode, RPL 20 um, Noritsu chain, timing fixed)
  full : film density D (uniform exposure), printed with anchor so that mean code = c (frame-matched: real tile at code c in a
         frame whose negative has density D there), same native-grid render -> triangle resample -> lab tone -> 3-tap sharpen.
Output: 8-bit rounded luma planes -> est.frame_tiles; optional JPEG with the RPL B&W table (4:4:4) via Pillow.
usage: python model_tiles.py OUT.npz grain FILM DEV c1,c2,...   |  python model_tiles.py OUT.npz full FILM DEV D:c,D:c,...
"""
import io
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
import numpy as np   # noqa: E402
import est           # noqa: E402

PX = 20.0
N = 448
# RPL B&W "q≈85" luma / chroma tables (natural order), 4:4:4 (frames MINUS2/3, NORMAL, PLUS1/2 of Tri-X; MINUS1/2, NORMAL, PLUS4 HP5+)
QY = [2, 2, 3, 4, 5, 6, 8, 11, 2, 2, 2, 4, 5, 7, 9, 11, 3, 2, 3, 5, 7, 9, 11, 12, 4, 4, 5, 7, 9, 11, 12, 12, 5, 5, 7, 9, 11, 12, 12, 12,
      6, 7, 9, 11, 12, 12, 12, 12, 8, 9, 11, 12, 12, 12, 12, 12, 11, 11, 12, 12, 12, 12, 12, 12]
QC = [3, 3, 7, 13, 15, 15, 15, 15, 3, 4, 7, 13, 14, 12, 12, 12, 7, 7, 13, 14, 12, 12, 12, 12, 13, 13, 14, 12, 12, 12, 12, 12,
      15, 14, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12]


def jpeg_luma(Y8, qy=QY, qc=QC, sub=0):
    """8-bit grey plane -> RGB JPEG with the given natural-order tables -> decoded Y plane (no colour conversion)."""
    from PIL import Image
    im = Image.fromarray(np.repeat(Y8.astype(np.uint8)[..., None], 3, -1), "RGB")
    b = io.BytesIO()
    im.save(b, "JPEG", qtables=[qy, qc], subsampling=sub)
    b.seek(0)
    j = Image.open(b)
    j.draft("YCbCr", j.size)
    return np.asarray(j, float)[..., 0]


def grain_plane(film, dev, code, seed=1, scanner="noritsu_rpl"):
    import silvergrain as sg
    from silvergrain.validation import measure as M
    v = ((code / 255 + 0.055) / 1.055) ** 2.4
    r = sg.apply_to_image(np.full((N, N, 3), v), film, dev, format=N * PX / 1000.0, mode="grain", scanner=scanner, seed=seed,
                          method="auto", film_gauge="120", timing="fixed")
    return M.to_code(r.linear)


def native_density(film, dev, D, seed=1):
    """Uniform exposure giving mean density D, rendered on the HS-1800 120 native grid, resampled to N x N (density)."""
    from silvergrain.image import GREY, expose, get_scanner, scan_grid, _to_output_grid
    from silvergrain.render import render
    ex = expose(np.full((N, N, 3), GREY), film, dev, format=N * PX / 1000.0)
    em = ex.emulsion
    lo, hi = -6.0, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.atleast_1d(em.mean_density(10.0 ** mid))[0]) < D:
            lo = mid
        else:
            hi = mid
    H0 = 10.0 ** (0.5 * (lo + hi))
    g = scan_grid(ex.rgb.shape, ex.px_um, ex.format, get_scanner("noritsu_rpl"), gauge="120")
    shp = tuple(g["shape_native"])
    rn = render(em, exposure=np.full(shp, H0), px_um=g["px_native"], seed=seed, method="auto")
    Dm = float(np.mean(rn.mean))
    rn = _to_output_grid(rn, shp, (N, N), 1)
    return np.asarray(rn.density, float).reshape(N, N), Dm, g


def full_plane(film, dev, D, code, seed=1, lab="rpl_noritsu", sharpen=True):
    from silvergrain.image import get_scanner, _sharpen3
    from silvergrain.labtone import tone
    Dn, Dm, g = native_density(film, dev, D, seed)
    T = tone(lab, "bw")[0]
    m = Dm - float(T.u_of(np.array([code]))[0])
    C = T.code_of(Dn - m)
    sc = get_scanner("noritsu_rpl")
    if sharpen:
        C = 255.0 * _sharpen3(C / 255.0, sc.sharpen_kx, sc.sharpen_ky, g["ccd_axis"])
    return np.clip(C, 0, 255)


def measure(Y):
    Y8 = np.clip(np.round(Y), 0, 255)
    out = {}
    for tag, P in (("raw", Y8), ("jpeg", jpeg_luma(Y8))):
        recs, P2, D = est.frame_tiles(P, want_dct=True, lo=-1, hi=256)
        keys = list(recs[0].keys())
        out[tag] = (np.array(keys), np.array([[x[k] for k in keys] for x in recs], float), P2, D)
    return out


def job(a):
    kind, film, dev, spec = a
    if kind == "grain":
        Y = grain_plane(film, dev, float(spec))
    else:
        D, c = spec
        Y = full_plane(film, dev, float(D), float(c))
    return spec, measure(Y)


def main(dst, kind, film, dev, specs):
    dev = None if dev == "none" else dev
    if kind == "grain":
        items = [float(s) for s in specs.split(",")]
    else:
        items = [tuple(float(v) for v in s.split(":")) for s in specs.split(",")]
    with Pool(int(__import__("os").environ.get("NPROC", 3))) as p:
        res = p.map(job, [(kind, film, dev, s) for s in items])
    save = {}
    for i, (spec, m) in enumerate(res):
        save[f"spec_{i}"] = np.atleast_1d(np.array(spec, float))
        for tag, (keys, rec, P2, D) in m.items():
            save[f"{tag}_rec_{i}"] = rec; save[f"{tag}_P2_{i}"] = P2; save[f"{tag}_dct_{i}"] = D; save["keys"] = keys
    save["n"] = np.array(len(res))
    np.savez_compressed(dst, **save)


if __name__ == "__main__":
    main(*sys.argv[1:6])


# ---- colour (Portra 400): per-channel planes, RPL colour JPEG (q~1 tables, 4:2:0)
Q1Y = [1] * 64
Q1C = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2] + [2] * 32


def colour_job(a):
    film, code = a
    import io as _io
    import silvergrain as sg
    from PIL import Image
    from silvergrain.image import srgb_encode
    v = ((code / 255 + 0.055) / 1.055) ** 2.4
    r = sg.apply_to_image(np.full((N, N, 3), v), film, None, format=N * PX / 1000.0, mode="grain", scanner="noritsu_rpl", seed=1,
                          method="auto", film_gauge="120", timing="fixed")
    C8 = np.clip(np.round(255 * srgb_encode(np.clip(r.linear, 0, 1))), 0, 255).astype(np.uint8)
    b = _io.BytesIO(); Image.fromarray(C8, "RGB").save(b, "JPEG", qtables=[Q1Y, Q1C], subsampling=2); b.seek(0)
    J = np.asarray(Image.open(b).convert("RGB"), float)
    out = {}
    for tag, P in (("raw", C8.astype(float)), ("jpeg", J)):
        for c, ch in enumerate("RGB"):
            recs, P2, _ = est.frame_tiles(P[..., c], lo=-1, hi=256)
            keys = list(recs[0].keys())
            out[f"{tag}_{ch}"] = (np.array(keys), np.array([[x[k] for k in keys] for x in recs], float), P2)
    return code, out


def colour_main(dst, film, codes):
    with Pool(3) as p:
        res = p.map(colour_job, [(film, float(c)) for c in codes.split(",")])
    save = {"n": np.array(len(res))}
    for i, (code, o) in enumerate(res):
        save[f"spec_{i}"] = np.array([code])
        for k, (keys, rec, P2) in o.items():
            save[f"{k}_rec_{i}"] = rec; save[f"{k}_P2_{i}"] = P2; save["keys"] = keys
    np.savez_compressed(dst, **save)
