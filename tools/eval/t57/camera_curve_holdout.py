"""T57 留出检验: 未参与统计的相机, 机内 JPEG 反解后与同一张 RAW 的线性值相差多少档 (逐通道, 中灰对齐)。
    python tools/eval/t57/camera_curve_holdout.py X.RW2 ..."""
import io, sys
from pathlib import Path
import numpy as np, rawpy
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from filmlab.develop import _area_resize, srgb_decode, undevelop
for f in sys.argv[1:]:
    r = rawpy.imread(f)
    J = srgb_decode(np.asarray(Image.open(io.BytesIO(r.extract_thumb().data)).convert("RGB"), float) / 255)
    R = r.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, half_size=True, highlight_mode=rawpy.HighlightMode.Clip) / 65535.0
    n = (round(150 * J.shape[0] / J.shape[1]), 150)
    c = _area_resize((R.max(-1, keepdims=True) > 0.97).astype(float), n)[..., 0]
    R = _area_resize(R, n)
    ok = (c < 0.02)[..., None] & (R > 2e-4)
    for nm, X in (("sRGB decode", J), ("undevelop", undevelop(J))):
        X = _area_resize(X, n)
        d = np.log2(np.clip(X, 1e-6, None)) - np.log2(np.clip(R, 1e-6, None))
        m = ok & (X > 2e-4)
        d = d[m] - np.median(d[m & (np.abs(np.log2(np.clip(X, 1e-6, None) / 0.18)) < 0.5)])
        e = np.log2(np.clip(_area_resize(J, n)[m], 1e-6, None) / 0.18)
        print(Path(f).name, f"{nm:12s} RMS {np.sqrt((d ** 2).mean()):.2f} stops; median error by JPEG level:",
              " ".join(f"[{a},{a+1}) {np.median(d[(e >= a) & (e < a + 1)]):+.2f}" for a in range(-6, 3) if ((e >= a) & (e < a + 1)).sum() > 20))
