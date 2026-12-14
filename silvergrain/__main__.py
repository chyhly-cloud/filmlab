"""给任意照片加银盐颗粒的命令行 (T55k; T55l: 方向、色彩配置、HEIC、位深、透明度、元数据)。

    python -m silvergrain 输入 输出 [--film kodak_trix_400] [--developer d76] [--grain-scale 1.0] [--format 35mm]
                          [--mode grain|full] [--filter 25] [--ev 0] [--seed 0] [--bits 8|16] [--workers auto]
                          [--output-px N] [--timing auto|fixed] [--raw-p99 0.85] [--list]

输入 (photo.read_photo): JPEG / PNG / TIFF / WebP (8 / 16 位; 灰度、RGBA、调色板; CMYK 需嵌入 ICC), HEIC / HEIF (pillow-heif),
DNG 与相机 RAW (rawpy: 线性 ProPhoto → 工作空间, 再乘常数使亮度第 99 百分位 = --raw-p99)。EXIF 方向转正; 嵌入的 ICC
(Display P3 / Adobe RGB / ProPhoto …) 换到工作空间 (线性 sRGB 原色, 不截断)。
输出: .jpg / .png / .webp (8 位) 或 .png / .tif (8 / 16 位)。grain 模式写回输入的色彩空间并嵌入它的 ICC (RAW 写 Display P3),
full 模式写 sRGB; EXIF 保留 (方向置 1, 无缩略图), 透明度在 PNG / TIFF / WebP 里保留, ImageDescription 记录参数。
结果与 --workers 无关 (逐位相同)。--list 列出可用的胶片、显影液与画幅。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .photo import RAW_EXT  # noqa: F401  (T55k 的接口)


def read_raw(path, p99=0.85):
    """相机 RAW / DNG → 工作空间的线性值 (float64, (h, w, 3); 广色域颜色不截断)。需要 rawpy。"""
    from .photo import read_raw as _rr
    try:
        return _rr(path, p99).linear
    except ImportError as e:
        raise SystemExit(str(e)) from e


def read_input(path, p99=0.85):
    """路径 → photo.Photo (像素交给 apply_to_image, 不再复制)。读不了时 SystemExit 并说明原因。"""
    from .photo import read_photo
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"找不到输入文件: {path}")
    try:
        ph = read_photo(p, p99)
    except (ImportError, ValueError) as e:
        raise SystemExit(f"{p.name}: {e}") from e
    except OSError as e:
        raise SystemExit(f"{p.name}: 无法读取 ({e})") from e
    ph.transfer = True
    return ph


def write_output(path, lin, bits=8, photo=None, mode="grain", params=None):
    from .image import save_image
    try:
        save_image(path, lin, bits, photo=photo, mode=mode, params=params)
    except ValueError as e:
        raise SystemExit(str(e)) from e


def _list():
    import silvergrain as sg
    print("胶片 (--film):")
    for k, f in sg.films().items():
        print(f"  {k:28s} {f.name}")
    print("显影液 (--developer; 黑白片, 默认 d76; 彩色片按片的原生冲洗):")
    for k, d in sg.developers().items():
        print(f"  {k:28s} {d.name}")
    print("画幅 (--format, 或长边毫米数):", ", ".join(sg.FILM_FORMATS))


def parser():
    p = argparse.ArgumentParser(prog="python -m silvergrain", description="给照片加银盐颗粒 (silvergrain)")
    p.add_argument("input", nargs="?"); p.add_argument("output", nargs="?")
    p.add_argument("--film", default="kodak_trix_400", help="胶片 (--list 列出)")
    p.add_argument("--developer", default=None, help="显影液 (黑白; 默认 d76)")
    p.add_argument("--grain-scale", type=float, default=1.0, help="颗粒粗细 k (0.5–3)")
    p.add_argument("--format", default="35mm", help='画幅 ("35mm", "645", "6x7" … 或长边毫米数)')
    p.add_argument("--mode", default="grain", choices=("grain", "full"), help="grain = 只加颗粒; full = 整卷胶片的影调与颜色")
    p.add_argument("--filter", default=None, help="Wratten 滤镜号 (例 25)")
    p.add_argument("--ev", type=float, default=0.0, help="曝光补偿 (档)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bits", type=int, default=8, choices=(8, 16))
    p.add_argument("--workers", default="auto", help='并行数 ("auto" 或整数; 不影响结果)')
    p.add_argument("--output-px", type=int, default=None, help="输出长边像素 (默认原尺寸)")
    p.add_argument("--timing", default="auto", choices=("auto", "greyworld", "fixed"), help="full 模式的冲印店定光")
    p.add_argument("--raw-p99", type=float, default=0.85, help="RAW: 亮度第 99 百分位缩放到这个线性值 (0 = 不缩放)")
    p.add_argument("--list", action="store_true", help="列出胶片、显影液与画幅")
    p.add_argument("-q", "--quiet", action="store_true")
    return p


def main(argv=None):
    import silvergrain as sg
    a = parser().parse_args(argv)
    if a.list:
        _list()
        return 0
    if not a.input or not a.output:
        parser().print_usage()
        return 2
    fmt = a.format if a.format in sg.FILM_FORMATS else float(a.format)
    workers = a.workers if a.workers == "auto" else int(a.workers)
    t = time.time()
    ext = Path(a.output).suffix.lower()
    if a.bits == 16 and ext not in (".png", ".tif", ".tiff"):
        raise SystemExit("16 位输出请用 .png 或 .tif")
    if ext not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"):
        raise SystemExit(f"不认识的输出格式: {ext} (支持 .jpg .png .tif .webp)")
    src = read_input(a.input, a.raw_p99)
    r = sg.apply_to_image(src, a.film, a.developer, a.grain_scale, fmt, a.output_px, a.mode, a.ev, filter=a.filter,
                          timing=a.timing, seed=a.seed, workers=workers)
    write_output(a.output, r.linear, a.bits, photo=r.source, mode=r.info.get("mode", a.mode), params=r.params)
    if not a.quiet:
        h, w = r.linear.shape[:2]
        inp = r.info.get("input", {})
        print(f"{a.output}: {w} × {h}, {r.info.get('film_name', a.film)}, {r.info.get('mode')}, 渲染法 {r.info.get('method')}, "
              f"输入 {inp.get('space', 'srgb')} {inp.get('bits', '')} 位, {time.time() - t:.1f} s", file=sys.stderr)
        for n in inp.get("notes", []):
            print(f"  注: {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
