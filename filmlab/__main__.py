"""命令行:  python -m filmlab 照片 -p kodak_portra_400 -o out.jpg
         python -m filmlab --list

照片可以是 RAW (DNG / CR2 / CR3 / NEF / ARW / RAF / RW2 …), 也可以是 JPEG / HEIC / TIFF / PNG。
管线、曝光与光源的规则见 filmlab/develop.py。--generation 指定一代研究管线, 走 T57 之前的命令行路径 (只读 RAW, 结果逐位不变)。"""
import argparse
import time

from .io import save_srgb
from .chemistry import PROCESSES
from .engine import FILM_FORMATS, Engine, Params
from .recipes import RECIPES, recipe
from .rawio import auto_expose, load_raw
from .stocks import list_stocks


def _parser():
    ap = argparse.ArgumentParser(prog="filmlab", description="照片 → 物理胶片模拟")
    ap.add_argument("photo", nargs="?", help="RAW / JPEG / HEIC / TIFF / PNG")
    ap.add_argument("-p", "--recipe", default="kodak_portra_400", help="配方或胶片名 (--list 查看)")
    ap.add_argument("-o", "--out", default="film.jpg", help="输出 (.jpg / .png / .tif)")
    ap.add_argument("--size", type=int, default=3000, help="长边像素 (不放大; 0 = 原尺寸)")
    ap.add_argument("--bits", type=int, default=8, choices=[8, 16], help="位深 (16 位用 .png / .tif)")
    g = ap.add_argument_group("拍摄")
    g.add_argument("--ev", type=float, default=0.0, help="曝光补偿: 单张多给 (+) / 少给 (−), 成片变亮 / 变暗")
    g.add_argument("--over", type=float, default=0.0, help="整卷多曝光的档数, 冲印店印回正常亮度 (底片更厚; 只对负片有意义)")
    g.add_argument("--exposure", choices=["meter", "photo"],
                   help="meter = 中央重点测光 (RAW 默认); photo = 照片自己的曝光 (JPEG 等默认)")
    g.add_argument("--illuminant", help="拍摄现场光源 (默认自动), 例: D55 日光 / T 钨丝灯 / BB4000 黑体 / FL2 冷白荧光灯 / FL11 三基色荧光灯 / LED-B3 白光 LED / HP1 钠灯")
    g.add_argument("--no-camera", action="store_true", help="RAW: 不做相机光谱修正 (默认在人造光下做: 实测敏感度, 没有就由 RAW 的颜色矩阵推算)")
    g.add_argument("--format", default="35mm", help="画幅: " + " / ".join(FILM_FORMATS) + ", 或底片长边 mm")
    g = ap.add_argument_group("冲洗与印放")
    g.add_argument("--process", help="冲洗工艺: " + " / ".join(PROCESSES))
    g.add_argument("--push", type=float, help="推 (+) / 拉 (−) 档数, 同时按提高后的 EI 曝光")
    g.add_argument("--bleach", type=float, help="漂白效率 0..1 (0 = 漂白旁路)")
    g.add_argument("--print", action="store_true", dest="print_", help="放大机印到相纸 (默认: 冲印店扫描)")
    g.add_argument("--paper", help="相纸 (负片印放用)")
    g.add_argument("--points", type=float, nargs=3, default=(0, 0, 0), metavar=("R", "G", "B"),
                   help="在自动光号上加减印放光号 (--print)")
    g.add_argument("--timing", choices=["frame", "gray", "standard"], help="冲印店定光方式 (默认自动)")
    g = ap.add_argument_group("颗粒")
    g.add_argument("--grain", type=float, help="颗粒量倍数 (0 = 无颗粒)")
    g.add_argument("--grain-scale", type=float, help="粗细: 晶体线性尺寸倍数 (1 = 该胶片)")
    g = ap.add_argument_group("研究")
    g.add_argument("--generation", help="指定一代研究管线 (filmlab.generation), 例 current; 走旧的命令行路径, 只读 RAW")
    g.add_argument("--wb", default="daylight", choices=["daylight", "camera", "auto"], help="(--generation) RAW 白平衡")
    ap.add_argument("--list", action="store_true", help="列出配方、工艺与胶片")
    return ap


def _illuminant(s):
    """光源名 → 原样返回; 不认识的名字给出可选项。"""
    import colour
    from . import spectral
    try:
        spectral.illuminant(s)
    except (KeyError, ValueError):
        raise SystemExit(f"未知光源 {s!r}; 可选 T, BB<色温>, {', '.join(colour.SDS_ILLUMINANTS)}")
    return s


def _format(s):
    """画幅名 → film_format; 数字 → frame_width_mm。"""
    try:
        return {"frame_width_mm": float(s)}
    except ValueError:
        if s not in FILM_FORMATS:
            raise SystemExit(f"未知画幅 {s!r}; 可选 {', '.join(FILM_FORMATS)} 或长边 mm")
        return {} if s == "35mm" else {"film_format": s}


def _options(a):
    kw = _format(a.format)
    if any(a.points):
        kw["printer_points"] = tuple(a.points)
    if a.print_:
        kw["output"] = "print"
    for k, v in [("paper", a.paper), ("process", a.process), ("bleach", a.bleach), ("grain", a.grain),
                 ("grain_scale", a.grain_scale), ("timing", a.timing)]:
        if v is not None:
            kw[k] = v
    return kw


def _research(a):
    """T57 之前的命令行路径: 平均测光, 只读 RAW, 引擎默认参数; 代际由 --generation 指定。"""
    from . import generation
    if a.generation not in generation.GENERATIONS:
        raise SystemExit(f"未知代际 {a.generation!r}; 可选 {', '.join(generation.GENERATIONS)}")
    generation.use(a.generation)
    kw = recipe(a.recipe)
    kw["exposure_ev"] = kw.get("exposure_ev", 0.0) + a.ev + a.over
    kw.update(printer_points=tuple(a.points), frame_width_mm=36.0)
    if a.wb != "daylight" and "scene_illuminant" not in kw and a.illuminant is None:
        kw["scene_illuminant"] = None      # 输入已被白平衡"拉正" → 按胶片自己的平衡光源
    if a.push is not None:
        kw["push"] = a.push
        kw["exposure_ev"] -= a.push
    if a.illuminant is not None:
        kw["scene_illuminant"] = a.illuminant
    kw.update(_options(a))
    rgb = auto_expose(load_raw(a.photo, max_size=a.size or None, white_balance=a.wb))
    eng = Engine(Params(**kw))
    out = eng.render(rgb)
    save_srgb(out, a.out)
    return out, eng.describe()


def _photo(a):
    from .develop import develop
    r = develop(a.photo, a.recipe, size=a.size or None, ev=a.ev, over=a.over, push=a.push, exposure=a.exposure,
                illuminant=a.illuminant, camera=None if a.no_camera else "auto", **_options(a))
    r.save(a.out, bits=a.bits)
    return r.linear, r.report()


def main(argv=None):
    a = _parser().parse_args(argv)
    if a.illuminant is not None:
        _illuminant(a.illuminant)
    if a.list or not a.photo:
        print("配方:", *RECIPES, sep="\n  ")
        print("冲洗工艺:", *[f"{k}  {v.note}" for k, v in PROCESSES.items()], sep="\n  ")
        for k, v in list_stocks().items():
            print(f"{k}:", *v, sep="\n  ")
        return
    t = time.time()
    out, report = _research(a) if a.generation else _photo(a)
    print(report)
    print(f"→ {a.out}  ({out.shape[1]}×{out.shape[0]}, {time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
