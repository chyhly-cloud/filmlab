"""Model film-side sigma_D (density x1000, after triangle resample and 3-tap sharpen in density) vs mean density D, est tiles."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from multiprocessing import Pool
import est
from model_tiles import native_density

def job(a):
    film, dev, D = a
    from silvergrain.image import get_scanner, _sharpen3
    sc = get_scanner("noritsu_rpl")
    Dn, Dm, g = native_density(film, dev, D, seed=3)
    Ds = _sharpen3(Dn, sc.sharpen_kx, sc.sharpen_ky, g["ccd_axis"]) * 1000.0
    recs, P2, _ = est.frame_tiles(Ds + 1000.0, lo=-1e9, hi=1e9)
    vp = np.array([r["var_px"] for r in recs]); vb = np.array([r["var_b2"] for r in recs])
    return dict(film=film, D=Dm, s_px=float(np.median(np.sqrt(vp))), s48=float(np.median(np.sqrt(vb)) * 40 / 42.5),
                nps=est.radial(P2).mean(0).tolist())

if __name__ == "__main__":
    items = [(f, d, D) for f, d in (("kodak_trix_400", "xtol"), ("ilford_hp5_plus", "d76")) for D in np.arange(0.2, 2.21, 0.1)]
    with Pool(3) as p:
        res = p.map(job, items)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for r in res: print(r["film"], round(r["D"], 3), round(r["s_px"], 2), round(r["s48"], 2))
