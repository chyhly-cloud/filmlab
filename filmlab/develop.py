"""统一入口 (T57): 任意一张照片 (RAW / JPEG / HEIC / TIFF / PNG) → 整卷胶片的完整物理链 → 成片。

    from filmlab.develop import develop
    r = develop("照片.jpg", "kodak_portra_400"); r.save("out.jpg"); print(r.report())

调用者只选胶片; 用哪一代管线、怎样曝光、怎样定光由下面的规则决定。规则只用照片自带的物理信息, 没有调色参数:

  管线    彩色片、反转片: COLOUR_CHAIN (光晕、冲印店实测颜色与黑位、染料颗粒); 黑白银盐片: BW_CHAIN (显式银粒、Noritsu 空间传递)。
  曝光    RAW: 胶片摄影师的中央重点测光 (rawio.film_metering 的读数, 不随机、不设镜头极限; exposure = "meter")。
          补偿: CineStill 800T +0.5 档 (13 条摄影师自述拍摄 EI 的中位数, tools/eval/ei_survey.tsv); 其他片种没有这种统计, 按包装感光度 (0)。
          EPFL 走廊按此得 ×3.2, 介于相机标称 (×1.6, 比真实扫描暗) 与 T06 会话常数 (×4.1, 比真实扫描亮) 之间。
          已显影的照片 (JPEG 等): 曝光是拍摄者定过的, 照片的中灰 (线性 0.18) = 胶片的中灰 (exposure = "photo")。
  影调    JPEG 等已被相机"显影"过一次: 先反解相机的影调曲线 (undevelop; 26 台相机的 RAW 与机内 JPEG 实测的中位曲线) 得到场景曝光。
  定光    彩色: 冲印店实测的逐帧颜色处理 (timing = "frame"; 亮度不逐帧调整, T08); 黑白: 按灰卡 (timing = "gray";
          黑白的逐帧自动反差会把灰卡印到码值 80); 放大机印相纸 (output = "print"): 按灰卡定光号。所以 ev = 单张多给的曝光, 成片随之变亮;
          整卷多曝光、冲印店印回正常亮度的情形用 over。
  照明    画面中位亮度超过 DAYLIGHT_CD_M2 时, 整幅只能是日光照明 (见该常数), 不再按区域猜灯的种类 ——
          否则白天的黄花会被当成钠灯 / LED 照亮的物体, 同一丛花印成两种颜色 (T57)。
          绝对亮度由 EXIF 的快门、光圈、感光度算出; 没有 EXIF 就不作判断。
  截断    日光级的画面、以及亮度未知的 JPEG: 截断处用保守的先验 (灯具、天空的典型 cd/m²); 其余 (夜景、室内) 用 T30 的灯亮度先验。
  光色    RAW 按固定日光白平衡读入, 场景光色保留。JPEG 等已被相机把光源颜色拉成中性: 把光源的颜色乘回去 ——
          日光级的画面用 D55, 其余假定摄影师用了与现场光相配的胶片 (= 胶片的平衡光源)。知道现场光源时用 illuminant 指定。
"""
import json
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import generation, grain as grain_model, lights, rawio, spectral
from .engine import Engine, Params
from .recipes import recipe
from silvergrain.render import AUTO_MIN_PX_UM_MACRO

COLOUR_CHAIN = "t62_base"          # t64_base (T64 日光映射) 使肤色变差, 只供研究
BW_CHAIN = "t62_bw"
MID_GRAY = 0.18
METER_BIAS_EV = {"cinestill_800t": float(np.median(rawio.EI_SURVEY_EV))}     # 摄影师习惯的曝光补偿; 其他片种 0
# 人工照明的照度上限 (量级): 办公室 300–500 lx, 精细检验台与商店橱窗 1000–2000 lx, 电视转播的体育场约 2000–2500 lx;
# 室外阴天约 1e4 lx, 晴天阴影 > 5e3 lx。平均反射率 0.18 的场景在 2500 lx 下的亮度 L = 0.18 · 2500 / π ≈ 143 cd/m²。
ARTIFICIAL_MAX_LX = 2500.0
DAYLIGHT_CD_M2 = MID_GRAY * ARTIFICIAL_MAX_LX / np.pi
LUMA = rawio.LUMA


@dataclass(eq=False)
class Developed:
    linear: np.ndarray               # 成片, 线性 sRGB (H, W, 3)
    engine: Engine
    info: dict = field(default_factory=dict)
    photo: object = None             # silvergrain.photo.Photo (非 RAW 输入; 供写回 EXIF)

    def save(self, path, bits=8, quality=95):
        from silvergrain.photo import write_photo
        write_photo(path, np.clip(self.linear, 0, None), self.photo, bits=bits, mode="full", params=None, quality=quality)
        return path

    def report(self):
        i = self.info
        L = i["scene_cd_m2"]
        lines = [f"管线: {i['generation']}, 定光 {i['timing']}",
                 f"曝光: {i['exposure']}",
                 "照明: " + (f"画面中位亮度约 {L:.3g} cd/m²" if L else "没有曝光 EXIF, 绝对亮度未知")
                 + (" → 整幅日光" if i["daylight"] else "")]
        if i["raw"]:
            lines.append("相机: " + ((f"{i['camera']}, 由 RAW 的颜色矩阵推算敏感度 (T63)" if "推算" in i["camera"] else f"{i['camera']}, 实测光谱敏感度 (T61)") + "; 只修正人造光" if i["camera"] else "没有可用的敏感度, 按标准观察者处理"))
        return "\n".join(lines + [self.engine.describe()])


def srgb_decode(v):
    v = np.asarray(v, float)
    return np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4)


def _area_resize(a, shape):
    """线性光按面积平均缩小 (像素收到的光是它面积上的积分); 不放大。"""
    from PIL import Image
    h, w = shape
    if (h, w) == a.shape[:2]:
        return a
    return np.stack([np.asarray(Image.fromarray(a[..., c].astype(np.float32)).resize((w, h), Image.BOX), float)
                     for c in range(a.shape[2])], -1)


def _fit(a, size):
    k = size / max(a.shape[:2]) if size else 1.0
    return a if k >= 1 else _area_resize(a, (max(1, round(a.shape[0] * k)), max(1, round(a.shape[1] * k))))


def _exif_exposure(exif):
    """PIL Exif → (快门 s, 光圈 N, 感光度); 缺任何一项返回 None。"""
    try:
        ifd = exif.get_ifd(0x8769)
        s = ifd.get(0x8827)
        t, n, s = float(ifd[0x829A]), float(ifd[0x829D]), float(s[0] if isinstance(s, (tuple, list)) else s)
        return (t, n, s) if min(t, n, s) > 0 else None
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def gray_luminance(t, n, s):
    """线性 0.18 对应的场景亮度 (cd/m²): 中灰曝光 H = 10 / S, 焦平面照度 q·L/N² (q = 0.65) → L = 10 N² / (q t S)。"""
    return 10.0 * n * n / (0.65 * t * s)


def meter_scale(rgb, bias=0.0):
    """中央重点测光 → 使读数落在中灰的倍数 (含补偿 bias 档)。rgb 用小图即可 (测光表本来就是大面积积分)。"""
    m, _ = rawio.film_metering(rgb, None, gray=MID_GRAY, bias_ev=bias)
    i = np.unravel_index(int(np.argmax(rgb @ LUMA)), rgb.shape[:2])
    return float((m[i] @ LUMA) / (rgb[i] @ LUMA))


def raw_exposure(path):
    """RAW 的 (快门 s, 光圈 N, 感光度); RAW 自己的 EXIF 缺项时 (例: Panasonic RW2 的感光度) 看内嵌预览 JPEG 的 EXIF。"""
    ex = rawio.exif_exposure(path)
    if ex is not None:
        return ex
    try:
        import io

        import rawpy
        from PIL import Image
        with rawpy.imread(str(path)) as raw:
            t = raw.extract_thumb()
        if t.format != rawpy.ThumbFormat.JPEG:
            return None
        return _exif_exposure(Image.open(io.BytesIO(t.data)).getexif())
    except Exception:                                     # 没有预览图 / 读不出
        return None


def _read_raw(path, size):
    """RAW → (线性 sRGB 原色 (场景光色保留, 1.0 = 截断), 画面中位亮度 cd/m² 或 None, 测光用的小图)。"""
    ex = raw_exposure(path)
    l_clip = 7.8 * gray_luminance(*ex) if ex else None    # ISO 12232: 饱和曝光 78/S = 中灰曝光 10/S 的 7.8 倍
    probe = rawio.load_raw(path, max_size=400, highlights="clip", denoise_raw=False)
    L = float(np.median(probe @ LUMA)) * l_clip if l_clip else None
    if L is not None and L > DAYLIGHT_CD_M2:
        rawio.HIGHLIGHT_RECON = "prior"                  # 只在本次调用内; develop 结束时恢复
    return _fit(rawio.load_raw(path, max_size=size), size), L, probe


@lru_cache(maxsize=1)
def _camera_curve():
    d = json.loads((Path(__file__).parent / "data" / "camera_jpeg_curve.json").read_text())
    return srgb_decode(np.array(d["codes"], float) / 255.0), MID_GRAY * 2.0 ** np.array(d["stops"], float)


def undevelop(lin):
    """相机 JPEG (解码后的线性值) → 场景曝光 (中灰 0.18 不变): 逐通道反解相机的影调曲线。
    相机已经把场景"显影"过一次 (S 形曲线); 直接当作场景曝光, 会与胶片自己的曲线叠成双重反差。
    两端: 最暗一档以下按比例到 0, 最亮一档以上按末段的对数斜率外推。"""
    y, x = _camera_curve()
    v = np.clip(np.asarray(lin, float), 0, None)
    ly, lx = np.log(y), np.log(x)
    out = np.exp(np.interp(np.log(np.clip(v, y[0], y[-1])), ly, lx))
    s = (lx[-1] - lx[-3]) / (ly[-1] - ly[-3])
    return np.where(v < y[0], x[0] / y[0] * v, np.where(v > y[-1], x[-1] * (np.maximum(v, y[-1]) / y[-1]) ** s, out))


def _read_photo(path, size, camera_curve=True):
    """已显影的照片 → (场景曝光, 线性 sRGB 原色, 相机白平衡已作用; 画面中位亮度或 None; Photo)。"""
    from silvergrain.photo import read_photo
    ph = read_photo(path)
    lin = np.asarray(ph.linear, float)
    ph.linear = None
    if lin.ndim == 2:
        lin = np.repeat(lin[..., None], 3, -1)
    # 三个通道都到顶才算截断: 相机把过亮的光源印成白; 只有一个通道到顶的多半是饱和的物体色, 不是光源
    clip = (lin.min(-1) >= srgb_decode(249.5 / 255.0)).astype(np.float32)
    if camera_curve:
        lin = undevelop(lin)
    lin, clip = _fit(lin, size), _fit(clip[..., None], size)[..., 0]
    ex = _exif_exposure(ph.exif)
    Lg = gray_luminance(*ex) if ex else None              # 中灰对应的场景亮度
    L = float(np.median(lin @ LUMA)) / MID_GRAY * Lg if ex else None
    if clip.any():
        top = float(undevelop(1.0)) if camera_curve else 1.0
        if L is None or L > DAYLIGHT_CD_M2:
            rawio.HIGHLIGHT_RECON = "prior"
        lin = top * rawio.reconstruct_highlights(lin / top, clip, np.random.default_rng(zlib.crc32(Path(path).stem.encode())),
                                                 top / MID_GRAY * Lg if ex else None)
    return lin, L, ph


def develop(path, film="kodak_portra_400", *, size=3000, ev=0.0, over=0.0, push=None, exposure=None, illuminant=None, chain=None, timing=None,
            format=None, grain=None, grain_scale=None, camera_curve=True, camera="auto", **params) -> Developed:
    """照片 → 胶片成片。
    film        配方或胶片名 (recipes.recipe, 含 "@显影液"、"+w25" 等后缀)
    size        成片长边像素 (不放大; None = 原尺寸)
    ev          单张多给 (+) / 少给 (−) 的曝光, 成片变亮 / 变暗
    over        整卷多曝光的档数, 冲印店印回正常亮度 (底片更厚; 反转片没有冲印店校正, 直接变亮)
    push        推 (+) / 拉 (−) 冲的档数, 同时按提高后的 EI 曝光
    exposure    "meter" = 中央重点测光 (RAW 的默认); "photo" = 照片的中灰就是胶片的中灰 (JPEG 等的默认;
                RAW 则按 ISO 12232, 中灰在饱和点的 10/78)
    illuminant  现场光源 ("D55" / "T" / "BB4000" …; None = 按模块说明的规则)
    camera_curve  JPEG 等: 反解相机的影调曲线 (默认); 输入本来就是场景线性或没有曲线的渲染时设 False
    camera      RAW: "auto" = 人造光下用该机型的实测光谱敏感度 (T61), 没有就由 RAW 的颜色矩阵推算 (T63); None = 不用; 或 camera.Camera
    format      画幅 (silvergrain.formats.FILM_FORMATS 的键); grain / grain_scale: 颗粒量 / 晶体线性尺寸倍数
    chain       指定代际 (generation.GENERATIONS; 默认自动); 其余关键字直接给 engine.Params"""
    from silvergrain.photo import RAW_EXT
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到输入文件: {path}")
    if exposure not in (None, "meter", "photo"):
        raise ValueError('exposure: "meter" / "photo"')
    name = str(film).split("+")[0].split("@")[0]
    bw = name in _silver_names()
    before = generation.active(), grain_model.SILVER_METHOD
    try:
        gen = chain or (BW_CHAIN if bw else COLOUR_CHAIN)
        generation.use(gen)
        rawio.METERING = "meter"                          # 代际里的会话常数只对 EPFL 那次拍摄成立 (T06); 结束时恢复
        kw = recipe(film)
        photo, raw = None, path.suffix.lower() in RAW_EXT
        if raw:
            rgb, L, probe = _read_raw(path, size)
        else:
            rgb, L, photo = _read_photo(path, size, camera_curve)
            probe = _fit(rgb, 400)
        daylight = L is not None and L > DAYLIGHT_CD_M2
        # 曝光
        how = exposure or ("meter" if raw else "photo")
        if how == "meter":
            bias = METER_BIAS_EV.get(name, 0.0)
            scale, note = meter_scale(probe, bias), "中央重点测光" + (f" {bias:+g} 档" if bias else "")
        else:
            scale, note = (MID_GRAY * 7.8, "ISO 12232 标称感光度") if raw else (1.0, "照片自己的曝光")
        light = "light_exposure" in generation.GENERATIONS[gen][1]
        rgb = rgb * scale if light else rgb * scale * 2.0 ** ev
        if light and ev:                                  # T62: 多给的光只乘光量, 不当成物体更亮
            kw["scene_ev"] = float(ev)
        # 光源
        if illuminant:
            kw["scene_illuminant"], kw["scene_lights"] = illuminant, None
        elif daylight:
            kw["scene_lights"] = None
            if not raw:
                kw["scene_illuminant"] = "D55"
        elif not raw:
            kw["scene_illuminant"], kw["scene_lights"] = _balance(kw), None
        if not raw:                                       # 相机把光源颜色拉成了中性: 乘回去
            rgb = rgb * lights.light_rgb(spectral.illuminant(kw["scene_illuminant"]))
        if raw and camera is not None and lights.WB_REFERENCE == "D65":
            from . import camera as cam_model
            kw["camera"] = cam_model.for_raw(path) if camera == "auto" else camera
        kw.setdefault("timing", "gray" if bw or params.get("output") == "print" else "frame")
        for k, v in (("timing", timing), ("film_format", None if format == "35mm" else format), ("grain", grain),
                     ("grain_scale", grain_scale)):
            if v is not None:
                kw[k] = v
        kw.setdefault("roll", None)
        kw.update(params)
        if push is not None:
            kw["push"] = push
        if over or push:
            kw["exposure_ev"] = kw.get("exposure_ev", 0.0) + over - (push or 0.0)
        eng = Engine(Params(**kw))
        # 黑白银粒: 像素相对颗粒足够大时用同一泊松模型的闭式协方差 (快几十倍; 逐粒渲染一整帧 Rodinal 要十几分钟)
        px = eng.frame_long_mm() * 1000.0 / max(rgb.shape[:2]) / kw.get("grain_scale", 1.0)
        grain_model.SILVER_METHOD = "closed_form" if px >= AUTO_MIN_PX_UM_MACRO else "explicit"
        out = eng.render(rgb)
        info = dict(generation=gen, timing=kw["timing"], exposure=f"{note}, ×{scale:.2f}" + (f", {ev:+g} 档" if ev else ""),
                    scale=scale, scene_cd_m2=L, daylight=daylight, raw=raw, illuminant=kw.get("scene_illuminant", "raw"),
                    camera=getattr(kw.get("camera"), "name", None),
                    size=out.shape[:2])
        return Developed(out, eng, info, photo)
    finally:
        generation.use(before[0])
        grain_model.SILVER_METHOD = before[1]


def _balance(kw):
    """胶片的平衡光源 (Portra 等 D55, 灯光片 T)。"""
    from .engine import _resolve
    return _resolve(kw["film"]).stock.reference_illuminant


def _silver_names():
    from .materials import BW_SILVER_FILMS, bw_t48_data
    return set(BW_SILVER_FILMS) | set(bw_t48_data())
