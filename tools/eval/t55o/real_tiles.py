"""T55o: per-tile measurements on the RPL frames (read images, store numbers only).
usage: python -I real_tiles.py RPL_ROOT OUT_DIR
B&W (Tri-X, HP5+): luma plane = JPEG Y decoded without colour conversion (Pillow draft 'YCbCr'), plus PIL 'L' (what T51b / T55n
used) for comparison. Portra 400: R, G, B (decoded RGB) and Y.  Also JPEG quantisation tables and subsampling per frame."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
import numpy as np                       # noqa: E402
from PIL import Image, JpegImagePlugin   # noqa: E402
import est                               # noqa: E402

FILMS = ("6_KODAK400TX", "7_ILFORDHP5PLUS", "2_KODAKPORTRA400")


def load_planes(f):
    im = Image.open(f)
    q = {int(k): list(v) for k, v in im.quantization.items()}
    samp = JpegImagePlugin.get_sampling(im)
    im.draft("YCbCr", im.size)
    ycc = np.asarray(im, float)
    rgb = np.asarray(Image.open(f).convert("RGB"), float)
    L = np.asarray(Image.open(f).convert("L"), float)
    return dict(Yraw=ycc[..., 0], L=L, R=rgb[..., 0], G=rgb[..., 1], B=rgb[..., 2]), q, samp


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for film in FILMS:
        frames = sorted((root / film).glob("*.jpg"))
        bw = "PORTRA" not in film
        chans = ("Yraw", "L") if bw else ("Yraw", "R", "G", "B")
        for ch in chans:
            recs, P2s, Ds = [], [], []
            for i, f in enumerate(frames):
                pl, q, samp = load_planes(f)
                meta[f"{film}/{f.name}"] = dict(q=q, sampling=samp, shape=list(pl["L"].shape))
                r, P2, D = est.frame_tiles(pl[ch], want_dct=(ch == "Yraw"))
                for x in r:
                    x["frame"] = i
                recs += r; P2s.append(P2)
                if D is not None:
                    Ds.append(D)
                print(film, ch, f.name, len(r), flush=True)
            keys = list(recs[0].keys())
            arr = np.array([[x[k] for k in keys] for x in recs], float)
            np.savez_compressed(out / f"{film}_{ch}.npz", keys=np.array(keys), rec=arr, P2=np.concatenate(P2s),
                                frames=np.array([f.name for f in frames]),
                                **({"dct": np.concatenate(Ds)} if Ds else {}))
    json.dump(meta, open(out / "jpeg_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
