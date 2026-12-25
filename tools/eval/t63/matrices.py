"""T63: 从 LibRaw 源码 src/tables/colordata.cpp 取 52 台实测相机的 D65 颜色矩阵 (数值来自 Adobe DNG Converter)。
用法: python3 matrices.py colordata.cpp > filmlab/data/camera_matrices.json"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from filmlab import camera
ALIAS = {"Canon Digital Rebel XTi": "EOS 400D", "Canon EOS R6m2": "EOS R6 Mark II", "Canon EOS R5m2": "EOS R5 Mark II", "Canon EOS 200D II": "EOS 250D"}   # 数据集名 → LibRaw 名

t = re.sub(r"//[^\n]*", "", open(sys.argv[1]).read())
tab = [(m, n, [int(x) for x in re.findall(r"-?\d+", v)]) for m, n, v in re.findall(r'LIBRAW_CAMERAMAKER_(\w+)\s*,\s*"([^"]*)"\s*,\s*-?\w+\s*,\s*-?\w+\s*,\s*\{([^}]*)\}', t)]
out = {}
for k in camera.names():
    maker, model = k.split(" ", 1); model = ALIAS.get(k, model)
    r = next((x for x in tab if x[0].lower() == maker.lower() and model.lower().startswith(x[1].lower())), None)        # LibRaw: 第一条前缀匹配
    if r and len(r[2]) >= 9: out[k] = dict(entry=r[1], xyz_to_cam=r[2][:9])
print(json.dumps(out, indent=0))
