"""照片文件的读写与色彩管理 (T55l): 方向、ICC 色彩配置、HEIC、位深、透明度、元数据。

工作空间: 线性 sRGB 原色 (BT.709 原色, D65 白; 与 spectra.py 的 RGB → XYZ 同一定义), 浮点, 不截断 ——
广色域照片 (Display P3 / Adobe RGB / ProPhoto) 里 sRGB 之外的颜色在工作空间里是负值或大于 1 的分量, 原样保留。
颜色的物理含义由 XYZ 决定 (RGB → XYZ → Jakob–Hanika 光谱, 查找表按色度 xy 覆盖整个光谱轨迹), 所以胶片收到的是
照片真实的颜色, 不是被截到 sRGB 色域边界的颜色。

读入 (read_photo):
  · 方向: EXIF Orientation (JPEG / PNG / WebP / TIFF) 作用到像素上, 输出是正的, 输出的 Orientation = 1。
    HEIF 的旋转 / 镜像 (irot / imir) 由 libheif 解码时完成, 其中的 EXIF Orientation 只是说明, 不再作用。
  · 色彩: 嵌入的 ICC 配置 (矩阵 / TRC 型: 自己解析, 浮点、逐位精确, 不经过 8 位); 没有 ICC 时看 EXIF ColorSpace +
    互操作索引 "R03" (Adobe RGB) 与 HEIF 的 nclx (原色 / 传递函数); 都没有 = sRGB。
    与 sRGB 等价的配置 (原色矩阵差 < 3e-3, TRC 差 < 半个 8 位码值) 走原来的路径 (sRGB 解码), 结果与 T55k 逐位相同。
    LUT 型 RGB 配置与 CMYK (JPEG / TIFF) 经 littlecms (Pillow ImageCms) 转成 sRGB (8 位); CMYK 没有 ICC 时报错。
  · 位深: 按数据类型与文件头 (uint8 → 255, uint16 → 65535, HEIF 10 / 12 位按 bit_depth), 不看像素最大值。
    16 位 PNG 经 imagecodecs (Pillow 只能读成 8 位), TIFF 经 tifffile。
  · 灰度、灰度 + 透明、RGBA (透明度另存, 输出格式支持时原样写回)、调色板 (按调色板展开)。
  · RAW / DNG (rawpy): LibRaw 解成线性 ProPhoto (16 位, 不截 sRGB 色域) → 工作空间; 亮度第 99 百分位缩放到 p99。
写出 (write_photo):
  · grain 模式保留照片: 写回输入的色彩空间, 嵌入输入的 ICC (显示效果与原图相同, 只多了颗粒)。RAW 没有 "原图",
    写 Display P3 (嵌入 P3 配置; 相机的饱和色超出 sRGB)。
  · full 模式写 sRGB (输入带配置时嵌入 sRGB 配置): 输出的影调与颜色是冲印店扫描的 sRGB 码值 (实测的 RPL Noritsu 影调
    T(D) 定义在 sRGB 码值上), 没有 sRGB 之外的颜色, 换成 P3 只多一次量化。
  · EXIF 原样保留 (Orientation 置 1, 去掉缩略图, 尺寸与 ColorSpace 按输出更新), ImageDescription / Software 记录
    silvergrain 的参数; JPEG / PNG / TIFF / WebP 嵌入 ICC。16 位 PNG 用自带的写入器 (Pillow 不能写 16 位彩色 PNG)。
"""
import struct
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ 色彩空间 --
D50 = np.array([0.9642, 1.0, 0.8249])                    # ICC 连接空间的白 (PCS)
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
_D65 = (0.3127, 0.3290)

SPACES = {   # 标准: IEC 61966-2-1 (sRGB), SMPTE EG 432-1 / Apple (Display P3), Adobe RGB (1998), ROMM / ProPhoto, ITU-R BT.2020
    "srgb": dict(name="sRGB", xy=((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), white=_D65, trc=("srgb",)),
    "display_p3": dict(name="Display P3", xy=((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), white=_D65, trc=("srgb",)),
    "adobe_rgb": dict(name="Adobe RGB (1998)", xy=((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)), white=_D65, trc=("gamma", 563 / 256)),
    "prophoto": dict(name="ProPhoto RGB", xy=((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)), white=(0.3457, 0.3585),
                     trc=("gamma", 1.8)),
    "rec2020": dict(name="Rec. 2020", xy=((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), white=_D65, trc=("bt709",)),
}
# LibRaw 的 sRGB → ProPhoto 矩阵 (libraw prophoto_rgb; 线性, 含 D65 → D50 的 Bradford): RAW 按 ProPhoto 解出后用它的逆回到工作空间
LIBRAW_SRGB_TO_PROPHOTO = np.array([[0.529317, 0.330092, 0.140588], [0.098368, 0.873465, 0.028169], [0.016879, 0.117663, 0.865457]])
RAW_EXT = (".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".raw", ".rwl", ".3fr", ".iiq")
HEIF_EXT = (".heic", ".heif", ".hif", ".avif")
ROWS = 512                     # T55p: 读写时按行条转换 (只影响内存)
ALPHA_EXT = (".png", ".tif", ".tiff", ".webp")


def _xy_to_XYZ(xy):
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def rgb_to_xyz(space):
    """线性 RGB → XYZ (白的 Y = 1, 该空间自己的白)。"""
    s = SPACES[space]
    P = np.stack([_xy_to_XYZ(p) for p in s["xy"]], 1)
    return P * np.linalg.solve(P, _xy_to_XYZ(s["white"]))


def _adapt(src_white, dst_white):
    a, b = _BRADFORD @ src_white, _BRADFORD @ dst_white
    return np.linalg.inv(_BRADFORD) @ np.diag(b / a) @ _BRADFORD


def colorants(space):
    """ICC 的着色剂矩阵 (列 = rXYZ, gXYZ, bXYZ; Bradford 适应到 D50, 与 ICC 配置里存的同一约定)。"""
    s = SPACES[space]
    return _adapt(_xy_to_XYZ(s["white"]), D50) @ rgb_to_xyz(space)


def to_working(C_src):
    """源空间线性 RGB → 工作空间 (线性 sRGB) 的 3 × 3 矩阵 (ICC 相对色度: 两边的 D50 着色剂矩阵)。"""
    return np.linalg.solve(colorants("srgb"), np.asarray(C_src, float))


# --------------------------------------------------------------- 传递函数 --
def _srgb_decode(v):
    from .image import srgb_decode
    return srgb_decode(v)


def _srgb_encode(v):
    from .image import srgb_encode
    return srgb_encode(v)


def trc_decode(trc, v):
    """码值 (0–1) → 线性。trc: ("srgb",) / ("gamma", g) / ("bt709",) / ("para", type, params) / ("table", array)。"""
    k = trc[0]
    v = np.clip(np.asarray(v, float), 0.0, 1.0)
    if k == "srgb":
        return _srgb_decode(v)
    if k == "gamma":
        return np.power(v, trc[1])
    if k == "bt709":
        return np.where(v < 0.081, v / 4.5, np.power((v + 0.099) / 1.099, 1 / 0.45))
    if k == "table":
        t = trc[1]
        return np.interp(v, np.linspace(0.0, 1.0, len(t)), t)
    if k == "para":
        f, p = trc[1], trc[2]
        g = p[0]
        if f == 0:
            return np.power(v, g)
        a, b = p[1], p[2]
        base = lambda: np.power(np.clip(a * v + b, 0.0, None), g)
        if f == 1:
            return np.where(v >= -b / a, base(), 0.0)
        if f == 2:
            return np.where(v >= -b / a, base() + p[3], p[3])
        if f == 3:
            return np.where(v >= p[4], base(), p[3] * v)
        if f == 4:
            return np.where(v >= p[4], base() + p[5], p[3] * v + p[6])
    raise ValueError(f"不支持的传递函数: {trc[:2]}")


def trc_encode(trc, y):
    """线性 → 码值 (0–1), trc_decode 的逆。"""
    k = trc[0]
    y = np.clip(np.asarray(y, float), 0.0, 1.0)
    if k == "srgb":
        return _srgb_encode(y)
    if k == "gamma":
        return np.power(y, 1.0 / trc[1])
    if k == "bt709":
        return np.where(y < 0.018, 4.5 * y, 1.099 * np.power(y, 0.45) - 0.099)
    if k == "table":
        t = np.maximum.accumulate(np.asarray(trc[1], float))
        return np.interp(y, t, np.linspace(0.0, 1.0, len(t)))
    if k == "para":
        f, p = trc[1], trc[2]
        g = p[0]
        if f == 0:
            return np.power(y, 1.0 / g)
        a, b = p[1], p[2]
        inv = lambda z: (np.power(np.clip(z, 0.0, None), 1.0 / g) - b) / a
        if f == 1:
            return np.clip(inv(y), 0.0, 1.0)
        if f == 2:
            return np.clip(inv(y - p[3]), 0.0, 1.0)
        if f == 3:
            yd = (a * p[4] + b) ** g
            lin = y / p[3] if p[3] else np.zeros_like(y)
            return np.clip(np.where(y >= yd, inv(y), lin), 0.0, 1.0)
        if f == 4:
            yd = (a * p[4] + b) ** g + p[5]
            lin = (y - p[6]) / p[3] if p[3] else np.zeros_like(y)
            return np.clip(np.where(y >= yd, inv(y - p[5]), lin), 0.0, 1.0)
    raise ValueError(f"不支持的传递函数: {trc[:2]}")


def is_srgb_trc(trc):
    """与 sRGB 传递函数的差在半个 8 位码值以内 (各种 "sRGB" 配置的曲线表与参数化写法都算)。"""
    if trc[0] == "srgb":
        return True
    v = np.linspace(0.0, 1.0, 1025)
    return float(np.max(np.abs(_srgb_encode(trc_decode(trc, v)) - v))) < 0.5 / 255


# ------------------------------------------------------------------- ICC --
def _s15(b, o):
    return struct.unpack(">i", b[o:o + 4])[0] / 65536.0


def parse_icc(data):
    """解析 ICC 配置 (v2 / v4): 色彩空间, 描述, 矩阵 / TRC (RGB) 或 kTRC (灰), 是否只有 LUT。"""
    b = bytes(data)
    if len(b) < 132 or b[36:40] != b"acsp":
        raise ValueError("不是 ICC 配置")
    out = dict(space=b[16:20].decode("latin1").strip(), pcs=b[20:24].decode("latin1").strip(), version=b[8],
               cls=b[12:16].decode("latin1"))
    n = struct.unpack(">I", b[128:132])[0]
    tags = {}
    for i in range(n):
        sig, off, ln = struct.unpack(">4sII", b[132 + 12 * i:144 + 12 * i])
        tags[sig.decode("latin1")] = (off, ln)

    def xyz(sig):
        o = tags[sig][0]
        return np.array([_s15(b, o + 8), _s15(b, o + 12), _s15(b, o + 16)])

    def trc(sig):
        o, ln = tags[sig]
        t = b[o:o + 4]
        if t == b"curv":
            cnt = struct.unpack(">I", b[o + 8:o + 12])[0]
            if cnt == 0:
                return ("gamma", 1.0)
            if cnt == 1:
                return ("gamma", struct.unpack(">H", b[o + 12:o + 14])[0] / 256.0)
            return ("table", np.frombuffer(b[o + 12:o + 12 + 2 * cnt], ">u2").astype(float) / 65535.0)
        if t == b"para":
            f = struct.unpack(">H", b[o + 8:o + 10])[0]
            k = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}[f]
            return ("para", f, tuple(_s15(b, o + 12 + 4 * j) for j in range(k)))
        raise ValueError(f"不支持的 TRC 类型 {t!r}")

    def desc():
        if "desc" not in tags:
            return ""
        o, ln = tags["desc"]
        t = b[o:o + 4]
        try:
            if t == b"desc":
                cnt = struct.unpack(">I", b[o + 8:o + 12])[0]
                return b[o + 12:o + 12 + cnt].split(b"\0")[0].decode("latin1")
            if t == b"mluc":
                ln0, off0 = struct.unpack(">II", b[o + 20:o + 28])
                return b[o + off0:o + off0 + ln0].decode("utf-16-be")
        except (struct.error, UnicodeDecodeError):
            pass
        return ""

    out["desc"] = desc()
    out["lut"] = any(k in tags for k in ("A2B0", "A2B1", "B2A0"))
    out["matrix"] = out["trc"] = out["ktrc"] = None
    try:
        if out["space"] == "RGB" and all(k in tags for k in ("rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC")):
            out["matrix"] = np.stack([xyz("rXYZ"), xyz("gXYZ"), xyz("bXYZ")], 1)
            out["trc"] = [trc("rTRC"), trc("gTRC"), trc("bTRC")]
        elif out["space"] == "GRAY" and "kTRC" in tags:
            out["ktrc"] = trc("kTRC")
    except (ValueError, KeyError, struct.error):
        out["matrix"] = out["trc"] = out["ktrc"] = None
    return out


def classify(icc):
    """解析结果 → 空间名: "srgb" (等价于 sRGB, 走原路径) / 已知广色域名 / "rgb_matrix" (其他矩阵型) / "gray" / "srgb_gray" /
    "lut" (只有 LUT 的 RGB) / "cmyk" / "other"。"""
    if icc["space"] == "RGB" and icc["matrix"] is not None and icc["pcs"] == "XYZ":
        name = "rgb_matrix"
        for k in SPACES:
            if np.max(np.abs(icc["matrix"] - colorants(k))) < 3e-3:
                name = k
                break
        if name == "srgb" and all(is_srgb_trc(t) for t in icc["trc"]):
            return "srgb"
        return "rgb_matrix" if name == "srgb" else name
    if icc["space"] == "GRAY" and icc["ktrc"] is not None:
        return "srgb_gray" if is_srgb_trc(icc["ktrc"]) else "gray"
    if icc["space"] == "RGB":
        return "lut"
    if icc["space"] == "CMYK":
        return "cmyk"
    return "other"


def _mluc_tag(text):
    s = text.encode("utf-16-be")
    return b"mluc" + bytes(4) + struct.pack(">II", 1, 12) + b"enUS" + struct.pack(">II", len(s), 28) + s


def _xyz_tag(v):
    return b"XYZ " + bytes(4) + b"".join(struct.pack(">i", int(round(x * 65536))) for x in v)


def _para_tag(trc):
    if trc[0] == "srgb":
        f, p = 3, (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
    elif trc[0] == "gamma":
        f, p = 0, (trc[1],)
    elif trc[0] == "bt709":
        f, p = 3, (1 / 0.45, 1 / 1.099, 0.099 / 1.099, 1 / 4.5, 0.081)
    elif trc[0] == "para":
        f, p = trc[1], trc[2]
    elif trc[0] == "table":
        t = np.round(np.clip(np.asarray(trc[1], float), 0, 1) * 65535).astype(">u2")
        return b"curv" + bytes(4) + struct.pack(">I", len(t)) + t.tobytes()
    else:
        raise ValueError(trc)
    return b"para" + bytes(4) + struct.pack(">HH", f, 0) + b"".join(struct.pack(">i", int(round(x * 65536))) for x in p)


def make_icc(space="srgb", gray=False, trc=None):
    """生成 ICC v4.3 显示器配置 (矩阵 / 参数化 TRC; 灰度为 kTRC)。用于 RAW 的 P3 输出、full 模式的 sRGB 输出与测试。"""
    s = SPACES[space]
    name = s["name"] + (" (gray)" if gray else "") + " — silvergrain"
    chad = _adapt(_xy_to_XYZ(s["white"]), D50)
    tags = [("desc", _mluc_tag(name)), ("cprt", _mluc_tag("No copyright, use freely")), ("wtpt", _xyz_tag(D50))]
    if gray:
        tags.append(("kTRC", _para_tag(trc or s["trc"])))
    else:
        C = colorants(space)
        tags += [("chad", b"sf32" + bytes(4) + b"".join(struct.pack(">i", int(round(x * 65536))) for x in chad.ravel())),
                 ("rXYZ", _xyz_tag(C[:, 0])), ("gXYZ", _xyz_tag(C[:, 1])), ("bXYZ", _xyz_tag(C[:, 2]))]
        p = _para_tag(s["trc"])
        tags += [("rTRC", p), ("gTRC", p), ("bTRC", p)]
    off = 128 + 4 + 12 * len(tags)
    table, body, seen = b"", b"", {}
    for sig, data in tags:
        if data in seen:                                # 共用同一份数据 (rTRC = gTRC = bTRC)
            o = seen[data]
        else:
            body += b"\0" * ((-len(body)) % 4)
            o = off + len(body)
            seen[data] = o
            body += data
        table += struct.pack(">4sII", sig.encode(), o, len(data))
    body += b"\0" * ((-len(body)) % 4)
    size = off + len(body)
    hdr = struct.pack(">I4sI4s4s4s", size, b"lcms", 0x04300000, b"mntr", b"GRAY" if gray else b"RGB ", b"XYZ ")
    hdr += struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + b"APPL" + bytes(4) + bytes(4) + bytes(4) + bytes(8) + bytes(4)
    hdr += b"".join(struct.pack(">i", int(round(x * 65536))) for x in D50) + b"sgrn" + bytes(16) + bytes(28)
    assert len(hdr) == 128
    return hdr + struct.pack(">I", len(tags)) + table + body


# ------------------------------------------------------------------- 照片 --
@dataclass
class Photo:
    """读入的照片: 工作空间的线性值 + 写回时需要的一切 (色彩空间、ICC、透明度、EXIF)。"""
    linear: np.ndarray = None           # 工作空间 (线性 sRGB 原色) (h, w, 3) 或灰度 (h, w); 不截断
    space: str = "srgb"                 # "srgb" (原路径) / "display_p3" / "adobe_rgb" / "prophoto" / "rec2020" / "rgb_matrix" / "gray" / "raw"
    icc: bytes = None                   # 输入嵌入的 ICC (写回时原样嵌入)
    trc: list = None                    # 源空间每通道的传递函数 (非 sRGB 路径)
    matrix: np.ndarray = None           # 源线性 → 工作线性 (3 × 3); None = sRGB 或灰度
    alpha: np.ndarray = None            # 透明度 (原数据类型, 已按方向转正)
    alpha_max: float = 255.0
    exif: object = None                 # PIL.Image.Exif (方向置 1, 去掉缩略图)
    bits: int = 8
    orientation: int = 1
    format: str = ""
    path: str = ""
    notes: list = field(default_factory=list)
    transfer: bool = False              # True: apply_to_image 直接接管像素 (不复制; 之后 linear 被清空)

    @property
    def wide(self):
        """工作空间里的值可以合法地超出 0–1 (广色域): grain 模式在源空间里保留照片。"""
        return self.matrix is not None or self.space == "raw"

    def output_matrix(self, mode="grain"):
        """工作空间 → 输出空间的线性矩阵 (None = sRGB)。"""
        if mode != "grain" or self.space in ("srgb", "gray", "srgb_gray"):
            return None
        if self.space == "raw":
            return np.linalg.inv(to_working(colorants("display_p3")))
        return np.linalg.inv(self.matrix) if self.matrix is not None else None

    def meta(self):
        """可写进 info 的说明 (JSON)。"""
        m = dict(path=self.path, format=self.format, space=self.space, bits=self.bits, orientation=self.orientation,
                 icc=None if self.icc is None else _icc_desc(self.icc), alpha=self.alpha is not None, notes=list(self.notes))
        m["encoding"] = "linear" if self.space == "raw" else "srgb" if self.space in ("srgb", "srgb_gray") else self.space
        return m

    def without_pixels(self):
        return replace(self, linear=None)


def _icc_desc(icc):
    try:
        return parse_icc(icc)["desc"]
    except ValueError:
        return "?"


def orient(a, o):
    """EXIF Orientation (1–8) → 正的像素 (与 PIL.ImageOps.exif_transpose 相同)。"""
    if a is None or o in (None, 0, 1):
        return a
    t = {2: lambda x: x[:, ::-1], 3: lambda x: x[::-1, ::-1], 4: lambda x: x[::-1], 5: lambda x: x.swapaxes(0, 1),
         6: lambda x: x.swapaxes(0, 1)[:, ::-1], 7: lambda x: x.swapaxes(0, 1)[::-1, ::-1], 8: lambda x: x.swapaxes(0, 1)[::-1]}
    return np.ascontiguousarray(t[int(o)](a)) if int(o) in t else a


def _clean_exif(exif):
    """输出用的 EXIF: Orientation = 1, 去掉缩略图 (IFD1 不写; IFD0 里的 JPEGInterchangeFormat 删掉)。"""
    if exif is None or len(exif) == 0:
        return exif
    for t in (0x0201, 0x0202):
        if t in exif:
            del exif[t]
    if 0x0112 in exif:
        exif[0x0112] = 1
    return exif


def _png_bit_depth(path):
    with open(path, "rb") as fh:
        h = fh.read(26)
    return h[24] if h[:8] == b"\x89PNG\r\n\x1a\n" else None


def _decode(arr, maxval, space, trc, matrix, gray):
    """整数 / 浮点码值 → 工作空间线性。sRGB 走原路径 (srgb_decode(码值 / 最大值), 与 T55k 逐位相同)。"""
    if not maxval:                                          # 浮点 = 源空间原色的线性值 (不经过传递函数)
        v = arr.astype(np.float64)
        return v @ matrix.T if (matrix is not None and not gray) else v
    lin = np.empty(arr.shape)
    for r0 in range(0, arr.shape[0], ROWS):                 # T55p: 按行条 (逐元素运算与行内矩阵乘, 结果逐位不变; 内存)
        v = arr[r0:r0 + ROWS].astype(np.float64) / maxval
        if space in ("srgb", "srgb_gray"):
            lin[r0:r0 + ROWS] = _srgb_decode(v)
        elif gray:
            lin[r0:r0 + ROWS] = trc_decode(trc[0], v)
        else:
            x = np.empty(v.shape)
            for c in range(3):
                x[..., c] = trc_decode(trc[c], v[..., c])
            lin[r0:r0 + ROWS] = x @ matrix.T if matrix is not None else x
    return lin


def _cms_to_srgb(im, icc, notes):
    """LUT 型 RGB 配置或 CMYK → sRGB (8 位, littlecms, 相对色度 + 黑点补偿)。"""
    import io
    from PIL import ImageCms
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    dst = ImageCms.createProfile("sRGB")
    if im.mode not in ("RGB", "CMYK"):
        im = im.convert("RGB")
    out = ImageCms.profileToProfile(im, src, dst, renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB",
                                    flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
    notes.append(f"{im.mode} ({_icc_desc(icc)}) 经 littlecms 转为 sRGB (8 位)")
    return np.asarray(out)


def _space_from_icc(icc, nch, notes):
    """ICC → (space, trc, matrix)。不能用的配置 → None (由调用者决定)。"""
    try:
        p = parse_icc(icc)
    except ValueError:
        notes.append("ICC 配置无法解析, 按 sRGB")
        return "srgb", None, None
    kind = classify(p)
    if nch == 1:
        if kind == "gray":
            return "gray", [p["ktrc"]], None
        if kind == "srgb_gray":
            return "srgb_gray", None, None
        if kind in ("srgb", "display_p3", "adobe_rgb", "prophoto", "rec2020", "rgb_matrix") and p["trc"]:
            # 灰度图带 RGB 配置: 中性 (r = g = b) 只用到 TRC
            return ("srgb_gray", None, None) if all(is_srgb_trc(t) for t in p["trc"]) else ("gray", [p["trc"][1]], None)
        notes.append(f"灰度图的 ICC ({p['desc']}) 不适用, 按 sRGB 传递函数")
        return "srgb_gray", None, None
    if kind == "srgb":
        return "srgb", None, None
    if kind in ("display_p3", "adobe_rgb", "prophoto", "rec2020", "rgb_matrix"):
        return kind, p["trc"], to_working(p["matrix"])
    return kind, None, None                                       # lut / cmyk / gray-on-rgb / other


def read_photo(path, raw_p99=0.85):
    """读照片文件 → Photo (见模块说明)。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到输入文件: {path}")
    ext = p.suffix.lower()
    if ext in RAW_EXT:
        return read_raw(p, raw_p99)
    if ext in HEIF_EXT:
        return _read_heif(p)
    from PIL import Image
    im = Image.open(p)
    fmt, mode = im.format, im.mode
    notes = []
    icc = im.info.get("icc_profile") or None
    exif = im.getexif()
    o = int(exif.get(0x0112, 1) or 1)
    if fmt == "TIFF":
        exif = _tiff_exif(exif)
    maxval = 255.0
    arr = None
    if fmt == "TIFF":
        arr, maxval, icc = _tiff_pixels(p, im, icc, notes)
    elif fmt == "PNG" and _png_bit_depth(p) == 16 and mode not in ("I;16", "I;16B", "I;16L", "I"):
        try:
            import imagecodecs
            arr = imagecodecs.png_decode(p.read_bytes())
            maxval = 65535.0
        except ImportError:
            notes.append("16 位彩色 PNG 按 8 位读入 (完整 16 位需要 imagecodecs: pip install imagecodecs)")
    if arr is None:
        if mode in ("P", "PA"):
            im = im.convert("RGBA" if (mode == "PA" or "transparency" in im.info) else "RGB")
        elif mode == "1":
            im = im.convert("L")
        elif mode == "CMYK":
            if not icc:
                raise ValueError(f"{p.name}: CMYK 图像没有嵌入 ICC 配置, 无法确定颜色; 请先转成 RGB")
            arr = _cms_to_srgb(im, icc, notes)
            icc = None
        if arr is None:
            arr = np.asarray(im)
            if arr.dtype == np.uint16 or mode.startswith("I;16"):
                maxval = 65535.0
            elif arr.dtype.kind in "iu" and arr.dtype.itemsize > 1:        # Pillow "I" (32 位整数; 16 位灰度 PNG 的旧读法)
                arr = arr.astype(np.uint16) if arr.max() <= 65535 else arr
                maxval = 65535.0 if arr.dtype == np.uint16 else float(np.iinfo(arr.dtype).max)
            elif arr.dtype.kind == "f":
                maxval = 0.0                                               # 浮点 = 线性 (源空间的原色)
    return _finish_read(arr, maxval, icc, exif, o, fmt, str(p), notes, im)


def _sub_ifd(exif, tag):
    """EXIF / GPS 子 IFD 的字典 (Exif 里的互操作子 IFD 也展开成字典)。"""
    d = dict(exif.get_ifd(tag)) if tag in exif else {}
    if tag == 0x8769 and 0xA005 in d and not isinstance(d[0xA005], dict):
        d[0xA005] = dict(exif.get_ifd(0xA005))
    return d


def _tiff_exif(exif):
    """TIFF 的 IFD0 混着图像结构的标签 (条带偏移等); 只取相机信息与 EXIF / GPS 子 IFD, 重新装成独立的 EXIF。"""
    from PIL import Image
    e = Image.Exif()
    for t in _IFD0_COPY + (0x0112, 0x010E, 0x0131):
        if t in exif:
            e[t] = exif[t]
    for t in (0x8769, 0x8825):
        d = _sub_ifd(exif, t)
        if d:
            e[t] = d
    out = Image.Exif()
    out.load(e.tobytes())
    return out


def _tiff_pixels(p, im, icc, notes):
    try:
        import tifffile
    except ImportError:
        notes.append("没有 tifffile: TIFF 由 Pillow 读 (16 位彩色读不了; pip install tifffile imagecodecs)")
        return None, 255.0, icc
    with tifffile.TiffFile(p) as tf:
        page = tf.pages[0]
        ph = int(page.photometric)
        tag = page.tags.get(34675)
        if tag is not None and not icc:
            icc = bytes(tag.value)
        if ph in (0, 3, 5) or page.bitspersample == 1:      # 反白灰度 / 调色板 / CMYK / 二值: 交给 Pillow
            return None, 255.0, icc
        arr = page.asarray()
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.dtype == np.uint8:
        return arr, 255.0, icc
    if arr.dtype == np.uint16:
        return arr, 65535.0, icc
    if arr.dtype.kind == "f":
        notes.append("浮点 TIFF 按线性值读入")
        return arr, 0.0, icc
    raise ValueError(f"{p.name}: 不支持的 TIFF 数据类型 {arr.dtype}")


def _finish_read(arr, maxval, icc, exif, o, fmt, path, notes, im=None):
    """像素数组 (原方向) + 元数据 → Photo。"""
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    alpha = None
    if arr.ndim == 3 and arr.shape[2] in (2, 4):
        alpha = arr[..., -1]
        arr = arr[..., 0] if arr.shape[2] == 2 else arr[..., :3]
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(f"{path}: 不支持 {arr.shape[2]} 通道的图像")
    gray = arr.ndim == 2
    space, trc, matrix = "srgb_gray" if gray else "srgb", None, None
    if icc:
        space, trc, matrix = _space_from_icc(icc, 1 if gray else 3, notes)
        if space in ("lut", "cmyk", "other"):
            if im is None or maxval != 255.0:
                notes.append(f"ICC 配置 ({_icc_desc(icc)}) 不是矩阵型, 按 sRGB 解码")
                space = "srgb_gray" if gray else "srgb"
            else:
                arr = _cms_to_srgb(im.convert("RGB") if im.mode not in ("RGB", "CMYK") else im, icc, notes)
                arr = arr[..., :3]
                gray = False
                icc = None
                space = "srgb"
    elif not gray and exif is not None and exif.get_ifd(0x8769).get(0xA001) == 0xFFFF:
        interop = exif.get_ifd(0x8769).get(0xA005)
        idx = exif.get_ifd(0xA005).get(0x0001) if interop is not None else None
        if idx is not None and str(idx).strip("\0").upper() == "R03":
            space, trc, matrix = "adobe_rgb", [SPACES["adobe_rgb"]["trc"]] * 3, to_working(colorants("adobe_rgb"))
            icc = make_icc("adobe_rgb")
            notes.append("没有 ICC; EXIF ColorSpace = 未校准 + 互操作索引 R03 → Adobe RGB")
        else:
            notes.append("EXIF ColorSpace = 未校准, 没有 ICC 与 R03 标记, 按 sRGB")
    arr = orient(arr, o)
    alpha = orient(alpha, o)
    lin = _decode(arr, maxval, space, trc, matrix, gray)
    bits = 16 if maxval == 65535.0 else 8 if maxval == 255.0 else 32
    am = 65535.0 if (alpha is not None and alpha.dtype == np.uint16) else 255.0
    return Photo(lin, space, icc, trc, matrix, alpha, am, _clean_exif(exif), bits, o, fmt or "", path, notes)


def _read_heif(p):
    try:
        import pillow_heif
    except ImportError as e:
        raise ImportError("读取 HEIC / HEIF 需要 pillow-heif: pip install pillow-heif") from e
    hf = pillow_heif.open_heif(str(p), convert_hdr_to_8bit=False)
    info = hf.info
    arr = np.asarray(hf)
    bd = int(info.get("bit_depth") or 8)
    notes = []
    if arr.dtype == np.uint16 and bd < 16:                       # pillow-heif 把 10 / 12 位左移到 16 位
        arr = (arr >> (16 - bd)).astype(np.uint16)
    maxval = float((1 << bd) - 1) if arr.dtype == np.uint16 else 255.0
    from PIL import Image
    exif = Image.Exif()
    if info.get("exif"):
        raw = info["exif"]
        exif.load(raw[6:] if raw[:6] == b"Exif\0\0" else raw)
    icc = info.get("icc_profile") or None
    if not icc and info.get("nclx_profile"):
        icc = _nclx_icc(info["nclx_profile"], notes)
    ph = _finish_read(arr, maxval, icc, exif, 1, "HEIF", str(p), notes)   # 旋转 / 镜像已由 libheif 完成
    ph.bits = bd
    return ph


def _nclx_icc(n, notes):
    """HEIF nclx (ITU-T H.273 的原色 / 传递函数) → 等价的 ICC (None = sRGB)。"""
    prim, tr = int(n.get("color_primaries", 2)), int(n.get("transfer_characteristics", 2))
    if tr in (16, 18):
        raise ValueError("HDR (PQ / HLG) 的 HEIF 不支持; 请先导出 SDR 版本")
    space = {1: "srgb", 2: "srgb", 12: "display_p3", 9: "rec2020"}.get(prim)
    if space is None:
        notes.append(f"nclx 原色 {prim} 不认识, 按 sRGB")
        return None
    if tr not in (2, 13) and not (space == "rec2020" and tr in (1, 6, 14, 15)):
        notes.append(f"nclx 传递函数 {tr} 按 sRGB 曲线处理")
    if space == "srgb":
        return None
    notes.append(f"没有 ICC; nclx 原色 {prim} → {SPACES[space]['name']}")
    return make_icc(space)


def read_raw(path, p99=0.85):
    """相机 RAW / DNG → Photo (rawpy / LibRaw: 相机白平衡, 线性 ProPhoto 16 位 → 工作空间, 不截 sRGB 色域)。
    再乘常数使亮度 (BT.709) 的第 99 百分位 = p99 (相当于相机的曝光提升, 不改影调形状; p99 = 0 不缩放)。"""
    try:
        import rawpy
    except ImportError as e:
        raise ImportError("读取 RAW / DNG 需要 rawpy: pip install rawpy") from e
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True,
                              output_color=rawpy.ColorSpace.ProPhoto, highlight_mode=rawpy.HighlightMode.Blend)
    lin = rgb.astype(np.float64) / 65535.0
    lin = lin @ np.linalg.inv(LIBRAW_SRGB_TO_PROPHOTO).T
    if p99:
        Y = lin @ np.array([0.2126, 0.7152, 0.0722])
        q = float(np.percentile(Y, 99))
        if q > 0:
            lin *= p99 / q
    return Photo(lin, "raw", None, None, None, None, 255.0, None, 16, 1, "RAW", str(path),
                 ["RAW: LibRaw 线性 ProPhoto → 工作空间; grain 模式写 Display P3"])


# ------------------------------------------------------------------- 写出 --
def silvergrain_note(params):
    """记录参数的一行 (ASCII; 写进 ImageDescription / PNG 文本)。"""
    from . import __version__
    keep = ("film", "developer", "grain_scale", "format", "mode", "filter", "exposure_ev", "seed", "output_px", "lab", "scanner", "timing")
    s = " ".join(f"{k}={params[k]}" for k in keep if k in params and params[k] is not None)
    return f"silvergrain {__version__}: {s}".encode("ascii", "replace").decode()


def _out_exif(src_exif, note, size, srgb_out):
    from PIL import Image
    from . import __version__
    e = Image.Exif()
    if src_exif is not None and len(src_exif):
        e.load(src_exif.tobytes())
        for t in (0x8769, 0x8825):                            # 子 IFD 读成字典, 写出时按 Pillow 的嵌套 IFD 序列化
            if t in e:
                e.get_ifd(t)
    _clean_exif(e)
    e[0x010E] = note
    e[0x0131] = f"silvergrain {__version__}"
    if src_exif is not None and 0x8769 in e:
        ex = e.get_ifd(0x8769)
        ex[0xA001] = 1 if srgb_out else 0xFFFF
        if 0xA002 in ex or 0xA003 in ex:
            ex[0xA002], ex[0xA003] = int(size[1]), int(size[0])
    return e


def _resize_alpha(alpha, amax, shape):
    if alpha is None:
        return None
    a = alpha.astype(np.float64) / amax
    if a.shape != tuple(shape):
        from PIL import Image
        a = np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((shape[1], shape[0]), Image.BOX), np.float64)
    return np.clip(a, 0.0, 1.0)


def encode_for(lin, photo=None, mode="grain"):
    """工作空间线性 → (输出码值 0–1, 输出 ICC, 输出是否 sRGB)。sRGB 输出 = srgb_encode(clip(lin, 0, 1)) (与 save_image 相同)。"""
    if photo is None:
        return _srgb_encode(np.clip(lin, 0, 1)), None, True
    gray = lin.ndim == 2
    if gray:
        if mode == "grain" and photo.space == "gray":
            icc = photo.icc
            try:
                if parse_icc(icc)["space"] != "GRAY":               # 灰度图带的是 RGB 配置: 写同一 TRC 的灰度配置
                    icc = make_icc("srgb", gray=True, trc=photo.trc[0])
            except ValueError:
                icc = make_icc("srgb", gray=True, trc=photo.trc[0])
            return trc_encode(photo.trc[0], lin), icc, False
        icc = photo.icc if photo.space == "srgb_gray" else (make_icc("srgb", gray=True) if photo.icc else None)
        return _srgb_encode(np.clip(lin, 0, 1)), icc, True
    M = photo.output_matrix(mode)
    if M is None:
        icc = photo.icc if (photo.space == "srgb" and photo.icc) else (make_icc("srgb") if (photo.icc or photo.wide) else None)
        return _srgb_encode(np.clip(lin, 0, 1)), icc, True
    trc = photo.trc if photo.space != "raw" else [SPACES["display_p3"]["trc"]] * 3
    v = np.empty(lin.shape)
    for r0 in range(0, lin.shape[0], 512):                         # 按行条 (内存)
        x = lin[r0:r0 + 512] @ M.T
        np.clip(x, 0.0, 1.0, out=x)
        for c in range(3):
            v[r0:r0 + 512, ..., c] = trc_encode(trc[c], x[..., c])
    icc = photo.icc if photo.space != "raw" else make_icc("display_p3")
    return v, icc, False


def _quantize(lin, photo, mode, bits):
    """encode_for → round(码值 × 255 / 65535) 的整数数组, 按行条 (T55p: 逐元素运算, 结果逐位不变; 不建整幅的浮点码值)。"""
    scale = 65535.0 if bits == 16 else 255.0
    a = np.empty(lin.shape, np.uint16 if bits == 16 else np.uint8)
    icc, srgb_out = None, True
    for r0 in range(0, max(1, lin.shape[0]), ROWS):
        v, icc, srgb_out = encode_for(lin[r0:r0 + ROWS], photo, mode)
        v *= scale                                               # 原位 (= np.round(v * scale), 同一数值)
        np.round(v, out=v)
        a[r0:r0 + ROWS] = v.astype(a.dtype)
    return a, icc, srgb_out


def write_photo(path, lin, photo=None, bits=8, mode="grain", params=None, quality=95):
    """工作空间线性 → 文件 (见模块说明)。photo = None: 与 save_image 相同 (sRGB, 无元数据)。"""
    path = Path(path)
    ext = path.suffix.lower()
    if bits not in (8, 16):
        raise ValueError("bits: 8 / 16")
    if bits == 16 and ext not in (".png", ".tif", ".tiff"):
        raise ValueError("16 位输出请用 .png 或 .tif")
    if ext not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"):
        raise ValueError(f"不认识的输出格式: {ext}")
    a, icc, srgb_out = _quantize(lin, photo, mode, bits)
    scale = 65535.0 if bits == 16 else 255.0
    alpha = None
    if photo is not None and photo.alpha is not None and ext in ALPHA_EXT:
        alpha = np.round(_resize_alpha(photo.alpha, photo.alpha_max, a.shape[:2]) * scale).astype(a.dtype)
        a = np.concatenate([a if a.ndim == 3 else a[..., None], alpha[..., None]], -1)
    note = silvergrain_note(params or {}) if (params is not None or photo is not None) else None
    exif = _out_exif(photo.exif if photo is not None else None, note, a.shape[:2], srgb_out) if note else None
    if ext in (".tif", ".tiff"):
        return _write_tiff(path, a, icc, exif, note, alpha is not None)
    if ext == ".png" and bits == 16:
        return _write_png16(path, a, icc, exif, note)
    from PIL import Image, PngImagePlugin
    im = Image.fromarray(a)
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if exif is not None and ext in (".jpg", ".jpeg", ".png", ".webp"):
        kw["exif"] = exif.tobytes()
    if ext in (".jpg", ".jpeg"):
        kw["quality"] = quality
        if im.mode in ("RGBA", "LA"):
            im = im.convert(im.mode[:-1])
    elif ext == ".webp":
        kw["quality"] = quality
    elif ext == ".png" and note:
        pi = PngImagePlugin.PngInfo()
        pi.add_text("Software", exif[0x0131])
        pi.add_text("Description", note)
        kw["pnginfo"] = pi
    try:
        im.save(path, **kw)
    except ValueError:                                     # JPEG 的 EXIF 段 ≤ 64 KB: 去掉厂商备注 (MakerNote) 再写
        if "exif" not in kw:
            raise
        ex = exif.get_ifd(0x8769)
        ex.pop(0x927C, None)
        kw["exif"] = exif.tobytes()
        im.save(path, **kw)


def _png_chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def _write_png16(path, a, icc, exif, note):
    """16 位 PNG (灰度 / 灰度 + 透明 / RGB / RGBA), 带 iCCP、eXIf 与文本。"""
    h, w = a.shape[:2]
    c = 1 if a.ndim == 2 else a.shape[2]
    ct = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    rows = a.astype(">u2").reshape(h, w * c).view(np.uint8)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], 1)
    co = zlib.compressobj(6)
    idat = b"".join(co.compress(raw[i:i + 256].tobytes()) for i in range(0, h, 256)) + co.flush()
    out = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, ct, 0, 0, 0))]
    if icc:
        out.append(_png_chunk(b"iCCP", b"ICC profile\0\0" + zlib.compress(icc)))
    if exif is not None:
        b = exif.tobytes()
        out.append(_png_chunk(b"eXIf", b[6:] if b[:6] == b"Exif\0\0" else b))
    if note:
        out.append(_png_chunk(b"tEXt", b"Software\0" + str(exif[0x0131]).encode("latin1")))
        out.append(_png_chunk(b"tEXt", b"Description\0" + note.encode("latin1")))
    out += [_png_chunk(b"IDAT", idat), _png_chunk(b"IEND", b"")]
    Path(path).write_bytes(b"".join(out))


_IFD0_COPY = (0x010F, 0x0110, 0x0132, 0x013B, 0x8298)          # Make, Model, DateTime, Artist, Copyright


def _write_tiff(path, a, icc, exif, note, has_alpha):
    """TIFF (8 / 16 位, tifffile): ICC (34675)、ImageDescription、Software、IFD0 的相机信息, EXIF / GPS 子 IFD 追加在文件尾。"""
    try:
        import tifffile
    except ImportError as e:
        raise ValueError("写 TIFF 需要 tifffile: pip install tifffile") from e
    from PIL import TiffImagePlugin
    extratags = []
    if icc:
        extratags.append((34675, 7, len(icc), icc, True))
    sub = {}
    if exif is not None:
        for t in _IFD0_COPY:
            if t in exif and isinstance(exif[t], str):
                extratags.append((t, "s", 0, exif[t], True))
        for t in (0x8769, 0x8825):
            d = _sub_ifd(exif, t)
            if d:
                sub[t] = d
                extratags.append((t + 1, 4, 1, 0, True))               # 占位 (tifffile 不写 34665 / 34853): 写完后改回标签号与偏移
    photometric = "minisblack" if (a.ndim == 2 or a.shape[2] == 2) else "rgb"
    tifffile.imwrite(path, a, photometric=photometric, description=note, software=str(exif[0x0131]) if exif is not None else None,
                     extratags=extratags, metadata=None, extrasamples=("unassalpha",) if has_alpha else None)
    if not sub:
        return
    with tifffile.TiffFile(path) as tf:
        bo = tf.byteorder
        offs = {t: (tf.pages[0].tags[t + 1].offset, tf.pages[0].tags[t + 1].valueoffset) for t in sub}
    with open(path, "r+b") as fh:
        for t, d in sub.items():
            fh.seek(0, 2)
            pos = fh.tell()
            pos += pos % 2
            fh.seek(pos)
            ifd = TiffImagePlugin.ImageFileDirectory_v2(ifh=b"II*\0\0\0\0\0" if bo == "<" else b"MM\0*\0\0\0\0")
            for k, val in d.items():
                ifd[k] = val
            fh.write(ifd.tobytes(pos))
            entry, value = offs[t]
            fh.seek(entry)                                             # 标签号 34666 → 34665 (排序位置不变)
            fh.write(struct.pack(bo + "H", t))
            fh.seek(value)
            fh.write(struct.pack(bo + "I", pos))
