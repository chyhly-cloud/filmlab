"""silvergrain 独立检验: python -m silvergrain.validation [--quick] [--full-t50] [--only t46,t47,...] [输出.json]

各项 (只用颗粒数据, 不用任何 800T / filmlab 管线):
  t46       38 种胶片官方 RMS 颗粒度的留一 (T46)               — 与 data/t46_loo_reference.json 比较 (应逐位相同)
  t47       Schmidt Tri-X / D-76 四孔径、19 级密度、Kodak 48 µm (T47) — 与 data/t47_reference.json
  t47b      黑白片官方 RMS (T-Max) 与 Schmidt 6 种片 (T47b)        — 与 data/t47b_reference.json
  t50       显影液 (T50): D-76 参照与数据库参数的预测 (--full-t50: 全网格留一, 约 30 分钟)
  t53       颗粒粗细 k 的标度律 (T53, 闭式)                      — 与 data/t53_reference.json
  fastpath  黑白快速路径 (closed_form) 对显式银粒
  realscan  真实扫描的记录值 (T51b / T52 / T54-RPL / T51 谱形): 同码值、胶片侧、谱形 (不下载)
  scanner_fit T55e: Noritsu HS-1800 的线阵 CCD 采样链 (2D 颗粒谱 + 行列方差调制 + 直边; 彩色训练 → 彩色留出 → 黑白跨片种)
  t55g      T55g: 漫射收集的作用方式 (宏观 Callier), η 重标, σ 对密度的形状对独立数据; T47b / T50 在两种方式下
  t55h      T55h: Ilford 三维晶体片 (HP5+、FP4+) 的独立证据: Ilford 电影负片 RMS、三维晶体 σ–D 先验、RPL 翻拍的显影反差
  t55j      T55j: grain 模式黑点 (颗粒传递位置)、彩色自动定光 (RPL 灰世界检验)、k = 2 的闭式解阈值
  t55i      T55i: 彩色负片: 每层 σ(D) 对 Kodak 5219/5213/5207/5203、Noritsu 链的色度 (4:2:0 与色度平滑)、亮度胶片侧与暗部差距的归因
  t55m      T55m: grain 模式截断像素 (码值 255 / 0) 的印片位置; 独立证据: HP5+ σ(D) 形状 (grainifier)、Rodinal / D-76 (Schmidt)、
            彩负趾部 (Verita 200D、Shafer & DeCaro 1999)、Fuji 2005 RMS
  t55n      T55n: 冲印店影调的高光段 (实测肩部) 与近纸白的颗粒: 真实 RPL 读数对模型 (T55n 肩部 / T55b 直线外推)
  filmside  T55f: 原生网格上显式 vs closed_form 的尾巴; 配准得到的胶片侧 σ_D(D) 对模型
  labtone   T55b: 冲印店实测影调 (rpl_noritsu) 下 grain / full 模式的同码值颗粒, 对 Tri-X、HP5+ 与 RPL 彩负 5 种
结果写到 silvergrain/validation/results/report.json (或给定路径); 断点续跑: 已有的项不重算 (--redo 重算)。"""
import json
import sys
import time
from pathlib import Path

ORDER = ("t47", "t47b", "t53", "t50", "t55g", "t55h", "t55i", "t55j", "t55m", "t55n", "fastpath", "scanner_fit", "filmside", "realscan", "labtone", "t46")


def _default(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def main(argv):
    quick = "--quick" in argv
    dst = Path(next((a for a in argv if a.endswith(".json")), Path(__file__).resolve().parent / "results" / "report.json"))
    only = next((a.split("=", 1)[1].split(",") for a in argv if a.startswith("--only=")), ORDER)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rep = json.loads(dst.read_text()) if dst.exists() and "--redo" not in argv else {}
    for name in ORDER:
        if name not in only or name in rep:
            continue
        t = time.time()
        print(f"[{name}] ...", flush=True)
        if name == "t46":
            from .t46_official import run
            r = run(full=not quick)
        elif name == "t47":
            from .t47_schmidt import schmidt_four_apertures
            r = schmidt_four_apertures()
        elif name == "t47b":
            from .t47_schmidt import t47b
            r = t47b()
        elif name == "t50":
            from .t50_developers import full, quick as q
            r = dict(quick=q())
            if "--full-t50" in argv:
                r["full"] = full()
        elif name == "t53":
            from .t53_scale import run
            r = run()
        elif name == "fastpath":
            from .fastpath import run
            r = run(n=96 if quick else 160)
        elif name == "realscan":
            from .realscan import run
            r = run()
        elif name == "scanner_fit":
            from .scanner_fit import run
            r = run()
        elif name == "t55g":
            from .t55g_callier import run
            r = run()
        elif name == "t55h":
            from .t55h_ilford import run
            r = run()
        elif name == "t55i":
            from .t55i_colour import run
            r = run()
        elif name == "t55j":
            from .t55j_fixes import run
            r = run()
        elif name == "t55m":
            from .t55m_evidence import run
            r = run()
        elif name == "t55n":
            from .t55n_highlight import run
            r = run()
        elif name == "filmside":
            from .filmside import run
            r = run()
        elif name == "labtone":
            from .realscan import lab_compare
            r = lab_compare()
        r = json.loads(json.dumps(r, default=_default))
        r["_seconds"] = round(time.time() - t, 1)
        rep[name] = r
        dst.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=_default))
        print(f"[{name}] {r['_seconds']} s", flush=True)
    from .summary import summarize
    print(summarize(rep))


if __name__ == "__main__":
    main(sys.argv[1:])
