"""色彩科学引擎: 七个物理阶段。

  S0 场景     线性 RGB → 光谱 (基光谱; 可扩展近红外估算)
  S1 曝光     光源 × 滤镜 × 乳剂光谱感光度 → 每层 log H; 测光、老化、光晕、散射
  S2 冲洗     化学步骤序列 → 银 / 染料 / 卤化银 (chemistry.run); 颗粒
  S3 底片     染料光谱 + 银 + 片基 → 光谱透射率
  S4 印放     负像: 放大机光源 → 相纸感光 (光号自动定时); 正像: 直接观看
  S5 相纸     相纸也走自己的冲洗 (RA-4 / 黑白) → 反射 (或拷贝片透射) 光谱
  S6 观看     观看光源 × CIE 观察者 → XYZ → 显示器

校色原则 (和现实一致):
  · 负片: 冲印店按灰卡调整每张底片的印放光号 → 自动校色, 光号会报告出来
  · 反转片: 只有一次"材料校准" (标准冲洗、标准光源下让中灰中性, 用来抵消数据误差),
    之后任何偏离标准的条件 (交叉冲洗、错误光源、推冲) 造成的偏色都保留
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache

import re
import numpy as np
from scipy.optimize import least_squares

from . import chemistry, film, spectral
from .chemistry import PROCESSES, Process
from .materials import Emulsion, emulsion
from .stocks import WAVELENGTHS
from . import variation
from .negative import Negative

PRINTER_POINT = 0.025      # 1 个印放光号 = 0.025 logE (电影 / 冲印行业惯例)
GRAY = 0.184
# 默认的计算修正 (Params.corrections), 由 filmlab.generation.use() 按管线代际设置
DEFAULT_CORRECTIONS = ("gray_halo", "grain_aperture")
PLATE_REFLECTANCE = 0.2    # T15 相机压片板 (镜面) 反射率, 仅 "halo_plate" 时使用; 研究取值 (黑漆 ~0.05, 金属 ~0.5), 见 docs/tasks/T15_HALO_PHYSICS.md
# T36 哑光黑压片板的漫反射率 (仅 "halo_plate" + "halo_plate_lambert" 时使用, 取代 PLATE_REFLECTANCE);
# 物理范围 0.03–0.08 (哑光黑漆 / 黑色阳极氧化), 见 docs/tasks/T36_GREEN_W_PLATE.md
PLATE_REFLECTANCE_LAMBERT = 0.05
# T20 拍摄端眩光 (仅 "camera_glare" 时使用): η = 被散射的比例, r0 = 分布的核心半径 (µm, 胶片面), β = 尾部指数
CAMERA_GLARE = {"eta": 0.0, "r0_um": 100.0, "beta": 1.5}
# T41 拍摄端 (胶片相机镜头) 相对数码 RAW 多出的眩光 (仅 "camera_glare" + "camera_glare_t41" 时使用, 取代 CAMERA_GLARE)。
# 同一 Moffat 形状 (β = 1.5); η、r0 由 EPFL 同场景配对 (训练 4 景) 灯芯外 0–500 µm 环的 G、B 定 (模型里这两层几乎不含片基光晕),
# 留出 2 景同样最好。η = 1% 在普通镜头杂散光指数 (ISO 9358) 1–5% 的范围内。见 docs/tasks/T41_NEAR_FIELD_GLOW.md
CAMERA_GLARE_T41 = {"eta": 0.01, "r0_um": 200.0, "beta": 1.5}
# T26/T30 散射光到达片基时的角分布指数 cos^m 的校正值 (仅 "halo_forward" 时使用, 覆盖 Variation.forward;
# None = 不改)。4.0 由真实 800T 减带 remjet 对照的光晕剖面形状定 (T26, T28), 用户目视采纳 (T30)。
HALO_FORWARD = 4.0
# T68 片基光晕总能量的倍数 (仅 "halo_known_source" 时使用, 乘在 Variation.diffuse_fraction 上: 0.6 → 0.18)。由同一卷 800T 上亮度已知的光源定标:
# ISO 灰阶卡、灰阶楔 (白纸 / 黑布) 与可调光灯泡亮档三帧; 留出的中档三帧平均偏差 0.24 档 (原核 0.60)。见 docs/tasks/T68_HALATION_KNOWN_SOURCE.md
HALO_KNOWN_SOURCE = 0.303
HALATION_MEASURED = 0.1     # 历史实验值，仅供复现；旧 halo_edge 重复解码，倍率证据撤销，见 NONNEUTRAL_CHAIN_AUDIT.md
# 正常曝光的日光场景, 整张平均密度比灰卡低多少 (Portra 400, 39 张日光 RAW 按胶片测光模型、
# 不加补偿曝光的中位数, 四分位距 0.11; tools/eval 的 latd 测量)
LATD_NORMAL = -0.14
# 冲印店颜色处理的实测 (T07, docs/tasks/T07_LAB_COLOUR.md): 以固定光号 (800T 设计光源中灰印成中性) 为参照,
# 逐帧颜色偏移 = a − k·(底片整帧平均密度 − 档案中灰) (R−G、B−G, 密度)。EPFL 这家 Frontier 冲印店、
# 训练集 11 帧的回归 (tools/eval/t07_result.json, 提交 afbd990); 逐帧留一时 kR 0.62–0.68、kB 0.41–0.67。
# 只代表这家冲印店, 未经独立数据验证; 仅用于可选代际 next_lab ("lab_measured")。
LAB_MEASURED_COLOUR = {"R": (-0.02300027899845071, 0.6458938636987954),
                       "B": (0.007245716407750681, 0.3859439484936917)}
# T35 冲印店扫描影调的整体反差 (PrintTiming.s, 三通道同一个; 数字相纸曝光 = K − s·Dn), 仅 "lab_contrast" 时使用。
# EPFL 灰阶楔 R1-17-18 实测 (docs/tasks/T35_SCAN_TONE.md): 每通道印放光号放开 (O1, 冲印店本来拥有的自由度) 后,
# 中间 5–11 条的 log 输出与真实最一致的 s = 0.851 (只用 G 0.845, 全部 14 条 0.872)。负片 (Status M) 反差与 Kodak 5219
# 数据手册一致到 ±5% (G), 偏陡在扫描映射; 只代表这家冲印店。支点 = 设计光源中灰 (固定光号下中灰的亮度不变)。
LAB_SCAN_CONTRAST = 0.85
# T71 冲印店扫描的各通道反差 r (PrintTiming.M 的斜率, 绿 = 1, 支点 = 设计中灰; 仅修正项 "lab_channel", 只用于在 C-41 里冲的 ECN-2 乳剂)。
# 由同一卷 800T 上的三张中性卡 (灰阶楔、ISO 15739、TE226 灰阶行) 量得, 底片用厂家曲线 (c41_layers)。见 docs/tasks/T71_SCAN_CHANNEL_CONTRAST.md
LAB_CHANNEL_CONTRAST = (1.060, 1.0, 0.897)
# T44 冲印店输出的暗部黑位 (逐通道, 线性输出; 仅 "lab_shadow" 时使用): 输出 = β + (1 − β)·数字相纸输出, 即这家冲印店
# 文件的黑位比数字相纸代理 (OUTPUT_BLACK, 中性) 逐通道高 β。EPFL 18 帧已确认配对实测 (docs/tasks/T44_LAB_SHADOW_TONE.md):
# 每帧每通道的定光只由中间调 (对齐输出 0.05–0.6) 定, β 由其余格的暗部 (对齐输出 < 0.05) 跨帧共同拟合;
# R 0.0030 (按帧自助 95% 0.0015–0.0045), G 0.0015 (0–0.0030), B 0.0015 (0–0.0055); 留一帧时 R 0.0025–0.0040、
# G 0.0010–0.0025、B 0.0010–0.0025。只代表这家冲印店。
LAB_SHADOW_BLACK = (0.0030, 0.0015, 0.0015)
# T45 冲印店扫描仪的光学点扩散 (仅 "scan_psf" 时使用): 胶片面高斯 σ (µm)。EPFL Frontier 扫描 (6.60 µm/像素) 均匀区颗粒的
# 像素自相关 (滞后 1/2/3 像素 0.68/0.22/0.03, 3342 块中位) = 白噪声经高斯 σ 5.0 µm 再按像素方盒积分;
# 扣去染料云 σ 1.0 µm (filmlab.grain) 得 √(5.0² − 1.0²) = 4.9 µm。只在 σ ≥ 0.3 像素 (约 16 µm/像素以下) 时生效。
SCAN_PSF_UM = 4.9
# T51 冲印店扫描的空间传递 (仅 "scan_spatial" 时使用; docs/tasks/T51_LAB_SCANNER_SPATIAL.md): 扫描光学 σ、传感器孔径、
# 冲印店软件的亮度 USM 与色度降噪, 每家冲印店一组实测器件参数 (filmlab.scanning.spatial.LABS)。
# 用哪一家: Params.scan_spatial; 为 None 时用本常量 (由 generation.use 按代际设置); 再为 None 时按扫描仪型号 (SCAN_SPATIAL_BY_SCANNER)。
SCAN_SPATIAL_LAB = None
SCAN_SPATIAL_BY_SCANNER = {"frontier": "frontier_epfl", "frontier_neutral": "frontier_epfl", "noritsu": "noritsu_rpl"}
# T53 画幅 (Params.film_format; 默认 None = 用 Params.frame_width_mm): 名义画面尺寸 (长边, 短边) mm。
#   输入图像按"长边对长边"放在画面上 (长宽比不同时 = 画面里最大的同长宽比裁切; 要整幅画面先用 crop_to_format)。
#   冲印店的传感器孔径按同一输出像素数换算 (T52 3.1 的假设: 冲印店对各画幅输出与 35 mm 相近的像素数)。
from silvergrain.formats import FILM_FORMATS  # noqa: E402  (T55: 画幅表在 silvergrain/formats.py, 数值不变)


@dataclass
class Params:
    # ---- 材料
    film: str | Emulsion = "kodak_portra_400"
    paper: str | Emulsion | None = None        # None = 胶片推荐的相纸 / 拷贝片
    # ---- S0/S1 拍摄
    exposure_ev: float = 0.0                   # 相对于按包装感光度测光
    # T62: 单张多给的光 (档), 冲印店不补 → 成片变亮。只在 "light_exposure" (t62_*) 下使用, 只乘光量
    scene_ev: float = 0.0
    # 输入 RGB 的参考光源。默认 D55: RAW 以固定日光白平衡读入, 场景光色已包含在 RGB 里
    # (钨丝灯场景本身就是橙色的)。若输入已用相机白平衡"拉正", 设为 None = 胶片自己的平衡光源。
    # "raw" = RAW 日光白平衡下视为中性的光源 (lights.WB_REFERENCE: current 为 D55, next 为 LibRaw 实际的 D65)
    scene_illuminant: str | None = "raw"
    lens_filter: np.ndarray | None = None      # (81,) 镜头前滤镜光谱透射率
    # 带滤镜时的曝光补偿 (T49): None = 测光透过滤镜 (理想 TTL, 测光表与胶片光谱一致; 原有行为);
    # 数值 = 摄影师的做法: 不带滤镜测光, 再把曝光增加这个倍数 (数据表公布的滤镜系数, recipes.filter_factor)
    filter_factor: float | None = None
    # 场景照明: auto = 估计每个区域的光源类别 (日光 / 白炽 / 钠灯 / 荧光 / LED / 金卤),
    # 用真实光源光谱计算胶片曝光 (lights.py); None = 整个场景按 scene_illuminant 一种光源
    scene_lights: str | None = "auto"
    # 每类光源里用哪一款计算曝光: "random" = 按底片种子随机; "nearest" = 与该类所照区域的照明色度最接近的一款
    # (与光源识别用的同一判据, 见 lights.class_weights)
    light_member: str = "random"
    # 已核实的计算修正 (见 tools/eval/CRITERIA.md "计算审计"):
    #   "gray_halo"      定光用的中灰: 光晕与直接曝光用同一光源, 总量按画面用的多次反射核   [默认]
    #   "grain_aperture" 颗粒 RMS 的 48 µm 圆孔径按等面积换算                               [默认]
    #   "linear_white"   非日光光源的线性曝光映射保白点 (中性反射率的曝光精确)
    #   "paper_white"    数字相纸以相纸白为白 (介质相对渲染; 呈现约定)
    #   "paper_channel"  数字相纸的输出按通道独立 (中性灰阶不变, 去掉相纸染料 / D50 / sRGB 原色的跨通道换算;
    #                    T42, docs/tasks/T42_SATURATION.md; 可选)
    #   "halation_measured" 历史实验强度 ×HALATION_MEASURED（非实测，旧指标证据已撤销，仅供复现）
    #   "halo_oblique"   逐层、均匀深度平均的额外斜程衰减 (无自由参数; 可选)
    #   "halo_layered"   (配合 halo_oblique) 斜程衰减按层深度: 红层之上散射的光整层斜穿 (T11, 无自由参数; 可选)
    #   "camera_glare"   拍摄端 (镜头 / 柔光镜) 的眩光扩散, 不属于胶片 (T20, 参数 CAMERA_GLARE; 可选)
    #   "halo_return"    返回光按实际斜光程 1/cosθ 被各层吸收 (T15, 无自由参数; 可选)
    #   "halo_forward"   光晕核的散射角分布指数 cos^m 改用 HALO_FORWARD (T26; 可选)
    #   "c41_layers" ECN-2 乳剂 (800T) 在 C-41 里的每层显影响应用厂家实测曲线 (chemistry.C41_ON_ECN2; T70; 可选)
    #   "halo_known_source" 片基光晕的总能量由已知亮度的光源定标 (HALO_KNOWN_SOURCE), 多次往返保留率只计吸收 (T68; 配合 halo_forward; 可选)
    #   "halo_plate"     穿出片基背面的光被相机压片板反射回乳剂 (T15, 反射率 PLATE_REFLECTANCE; 可选)
    #   "halo_plate_lambert" (配合 halo_plate) 压片板按哑光朗伯漫反射处理, 反射率 PLATE_REFLECTANCE_LAMBERT (T36; 可选)
    #   "emulsion_mtf"   乳剂正面散射按 Kodak 5219 官方 MTF: 逐层二维指数 PSF (film.EMULSION_PSF_A_UM), 取代高斯 σ=4 µm (T41; 可选)
    #   "camera_glare_t41" (配合 camera_glare) 拍摄端眩光参数用 CAMERA_GLARE_T41 (T41; 可选)
    #   "halo_transport" 片基光晕按输运一致的表 (film.HALO_TRANSPORT_FILE: 同一叠层的 Monte Carlo, 散射不当作损失;
    #                    取代 halation_response 的 T_down·diffuse_fraction·back 与 cos^m 核、rho; T43; 可选)
    #   "halo_layered_perlayer" (配合 halo_layered) 按层深度的 w 逐层计算: 绿层用绿层之上散射的比例, 蓝层 0 (T36; 可选)
    #   "xyz_exposure"   人造光源的 RGB → 曝光映射在 XYZ 里做非负拟合 (T16 诊断, 未采用; 可选)
    #   "blue_xyz"       人造光源下蓝层的 RGB → 曝光映射改在 XYZ 里做非负拟合 (T16, 无参数; 可选):
    #                    sRGB 蓝通道为负的真实颜色 (钠灯下的黄、灯芯旁) 不再得到 0 蓝层曝光, 截断边界不再出现黄色硬边
    #   "lab_measured"   逐帧定光 (timing="frame") 改为实测的冲印店颜色处理 (LAB_MEASURED_COLOUR, 亮度不逐帧调整),
    #                    并且不套他店拟合的输出调整; 其他定光方式不受影响 (可选, 见 docs/tasks/T07_LAB_COLOUR.md)
    #   "lab_contrast"   (配合 lab_measured) 固定光号的整体反差 s 用灰阶楔实测的 LAB_SCAN_CONTRAST, 不再为 1 (T35; 可选)
    #   "lab_channel"    (配合 lab_measured、c41_layers) 冲印店扫描的各通道反差用三张中性卡实测的 LAB_CHANNEL_CONTRAST (T71; 可选)
    #   "lab_shadow"     冲印店输出的逐通道黑位 LAB_SHADOW_BLACK (输出 = β + (1 − β)·数字相纸输出; T44, 可选)
    #   "grain_t46"      (与 grain_silver 同用) 颗粒档案改为跨片种通用推导 (materials.grain_spec_t46: 感光度 → 晶体尺寸,
    #                    量子效率随晶体面积, 每晶体染料 / 银产量随机, 染料云大小随晶体与冲洗工艺; T46, 可选)
    #   "grain_t47"      (与 grain_silver 同用) 黑白片改为显式银粒 (filmlab.grain.render_silver: 晶体在连续坐标撒下、
    #                    按曝光显影、原位生成银丝团, exp(−Στ) 在透射率域积分到像素; 档案 materials.silver_spec; T47, 可选)
    #   "grain_silver"   颗粒按银盐物理 (filmlab.grain: 晶体尺寸分布 + 光子统计显影 + 染料云 / 银粒叠加,
    #                    参数取 materials.grain_spec 的胶片档案), 取代按感光度估算的 _grain (T45, 可选)
    #   "scan_psf"       扫描仪光学点扩散 SCAN_PSF_UM (透射率上高斯; T45, 可选)
    #   "scan_spatial"   冲印店扫描的空间传递 (T51, 可选): 扫描光学 σ 改用该冲印店的实测值, 传感器孔径, 冲印店软件的亮度 USM
    #                    与色度降噪 (filmlab.scanning.spatial; 哪一家见 Params.scan_spatial / SCAN_SPATIAL_LAB)
    # corrections=() 逐位复现 2026-10-18 之前的基线 (分支 baseline-legacy)。
    corrections: tuple = field(default_factory=lambda: DEFAULT_CORRECTIONS)
    frame_width_mm: float = 36.0
    # T53 画幅 (FILM_FORMATS 的键, 例 "half"、"110"、"645"): 设定时取代 frame_width_mm (= 画幅长边), 冲印店孔径按画幅换算;
    # None = 不改 (默认)。颗粒随画幅的变化只来自每个输出像素对应的胶片面积 (放大倍率), 是"真实"的变粗方式之一。
    film_format: str | None = None
    exposure_hook: object = None               # (rgb, H) -> H, 例: 红外伪彩的近红外估算
    # ---- S2 冲洗
    process: str | Process | None = None       # None = 原生工艺
    push: float = 0.0                          # 推 (+) / 拉 (−) 档数
    bleach: float | None = None                # 漂白效率, 0 = 漂白旁路
    # ---- S4 印放
    # 冲印店定光: frame = 按整张底片的平均密度 (自动冲印机 LATD 方式, 偏色基本被校正)
    #            gray  = 按拍摄光下的灰卡
    #            standard = 按标准光源下的灰卡, 不做逐张校正 (光源偏色会保留)
    timing: str = "gray"
    printer_points: tuple = (0.0, 0.0, 0.0)    # 在自动光号上手动加减 (R G B, +号 = 该层多曝光)
    print_filter: tuple = (0.0, 0.0, 0.0)      # Durst 分色滤镜 C M Y
    mid_gray: float = 0.18
    # ---- S4' 输出方式 (负片): scan = 冲印店扫描 (默认, 也是如今大多数胶片照片的样子); print = 放大机印到相纸
    output: str = "scan"
    scanner: str = "frontier"
    scan_profile: str | None = None            # None = 有该胶片的档案就用, 没有就用通用档案
    # 扫描的输出调整 (S4e, 冲印店风格的经验部分): "lab" = 饱和度矩阵 + 型号的输出 tint; None = 不做 (物理参考)
    output_conditioning: str | None = "lab"
    # 扫描定光 (S4c, 操作员变量)。scan_neutral: 不做逐帧颜色校正时以什么为中性 ——
    #   "profile" = 扫描仪通用档案 (Portra 800) 的中灰; "film" = 该胶片自己在设计光源下的中灰
    # scan_color_strength: 逐帧颜色校正力度; None = 按冲印店的随机范围 (variation.py)
    # scan_gray_balance: 逐帧灰平衡方法; None = scanning.timing.GRAY_BALANCE
    scan_neutral: str = "profile"
    scan_color_strength: float | None = None
    scan_gray_balance: str | None = None
    # 实验扫描影调: paper_only 只移除额外指数肩部, 保留同一定光和数字相纸。
    # 非实测扫描响应, 不改变默认或 next; 不保证高光/颜色改善。
    scan_shoulder: str = "exponential"
    # T51 冲印店扫描的空间传递用哪一家的实测参数 (scanning.spatial.LABS 的键; 仅 "scan_spatial" 时使用); None = engine 默认
    scan_spatial: str | None = None
    # ---- 颗粒
    grain: float = 1.0                         # 颗粒倍数 (1 = 按感光度估算)
    # T53 颗粒粗细 k (docs/tasks/T53_GRAIN_COARSENESS.md): 同一胶片的假想乳剂, 每个线性颗粒尺寸 ×k (晶体、银丝团 / 染料云、
    # 显影液成团半径); 投影遮光截面守恒 → 特性曲线不变, 颗粒结构 ×k, Selwyn σ√A ∝ k。感光度不随 k (唯一的非物理假设)。
    # 范围 grain.GRAIN_SCALE_RANGE (0.5–3); 只在银盐颗粒路径 ("grain_silver", t45_base 及以后) 上定义。1 = 不改。
    grain_scale: float = 1.0
    # T61 (docs/tasks/T61_CAMERA_SPECTRAL.md): 拍摄这张 RAW 的相机的实测光谱敏感度 (filmlab.camera.Camera); None = 假设相机就是
    # CIE 标准观察者 (原行为)。只对日光白平衡的 RAW 输入有意义, 白平衡参考须为 D65 (lights.WB_REFERENCE; t59_base 等)。
    camera: object | None = None
    # ---- 物理随机性 (variation.py): 哪一卷胶片 / 哪一次冲洗 / 第几张。roll=None 为标称值
    roll: int | None = 0
    lab: int | None = None
    frame: int = 0


from silvergrain.formats import crop_to_format  # noqa: E402,F401  (T53; T55 起在 silvergrain/formats.py)


def _resolve(x, default=None):
    if x is None:
        x = default
    return emulsion(x) if isinstance(x, str) else x


def _process(e: Emulsion, p: Params) -> Process:
    proc = p.process or e.native_process
    proc = PROCESSES[proc] if isinstance(proc, str) else proc
    if p.push:
        proc = proc.push(p.push)
    if p.bleach is not None:
        proc = proc.with_bleach(p.bleach)
    return proc


def _iso(e: Emulsion):
    import re
    m = re.search(r"(\d{2,4})", e.name)
    return float(m.group(1)) if m else 200.0


# --------------------------------------------------------------- S1 --
def _speed_point(e: Emulsion):
    """按包装感光度测光时, 中灰在原生冲洗的成像银曲线上的位置。
    负片: 感光点 (灰雾上 0.1) 再往上 0.9 logH; 反转片: 正像 D≈1.0 处 (第一显影银 = Dmax − 1.0)。"""
    x, S = e.log_exposure, e.S_nom[:, 1]
    if e.design == "reversal":
        return x[np.argmin(np.abs((e.halide_cap[1] - S) - 1.0))]
    return x[np.argmax(S > S.min() + 0.1)] + 0.9


class Engine:
    def __init__(self, p: Params):
        self.p = p
        if p.grain_scale != 1.0:                         # T53
            from .grain import check_grain_scale
            check_grain_scale(p.grain_scale)
            if "grain_silver" not in p.corrections:
                raise ValueError("grain_scale 只在银盐颗粒路径 (修正 grain_silver, t45_base 及以后的代际) 上定义")
        if p.film_format is not None and p.film_format not in FILM_FORMATS:
            raise KeyError(f"未知画幅 {p.film_format!r}; 可选 {', '.join(FILM_FORMATS)}")
        self.e = e = _resolve(p.film)
        if "c41_layers" in p.corrections and e.native_process == "ECN-2":     # T70
            self.e = e = e.with_(cross_develop={"C-41 CD": chemistry.C41_ON_ECN2})
        self.proc = _process(e, p)
        st = e.stock
        ref = st.reference_illuminant
        self.v = variation.sample(p.roll, p.frame, p.lab)
        if "halo_forward" in p.corrections and HALO_FORWARD is not None:     # T26: 角分布指数改用校正值 (各卷相同)
            self.v = replace(self.v, forward=float(HALO_FORWARD))
        if "halo_known_source" in p.corrections:      # T68: 总能量由已知光源定标, 多次往返只计吸收 (两者一起定的, 不单独使用)
            self.v = replace(self.v, diffuse_fraction=self.v.diffuse_fraction * HALO_KNOWN_SOURCE, bounce_turbidity=0.0)
        # 参考光源下的测光 / 灰卡: M_ref 接收"反射率" RGB —— 在日光白平衡的输入里,
        # 该光源照亮的中性灰卡本身带着光源的颜色 (钨丝灯下是橙色的), 先乘上它再计算曝光
        from . import lights
        _ref_method = self._map_method(ref)
        _m_ref = film.exposure_response(st, ref, p.lens_filter, _ref_method)
        _ill_ref = self._ill_ref = lights.light_rgb(spectral.illuminant(ref))
        self.M_ref = lambda rgb: _m_ref(np.asarray(rgb) * _ill_ref)
        scene_ill = lights.WB_REFERENCE if p.scene_illuminant == "raw" else p.scene_illuminant
        # 拍摄光下的灰卡在相机 (RAW 日光白平衡) 中的颜色: 拍摄光源 = 白平衡参考 (或输入已白平衡) 时为中性
        self._ill_scene = lights.light_rgb(spectral.illuminant(scene_ill)) \
            if p.scene_illuminant not in ("raw", None) else np.ones(3)
        self._scene_spec = spectral.illuminant(scene_ill or ref)
        _method = self._map_method(scene_ill or ref)
        self._scene_daylight = _is_daylight(scene_ill or ref)     # RAW 的颜色矩阵就在日光下标定, 日光类不再修正 (T63)
        self.M = film.exposure_response(st, scene_ill or ref, p.lens_filter, _method)
        self.halo = self._halation_response(st, scene_ill or ref, p.lens_filter, self.v, self._back_reflect, _method) \
            if e.halation > 0 and p.exposure_hook is None else None
        g = self._expose_lin(np.full((1, 1, 3), GRAY), self.M_ref, compensation=False)[0, 0]
        self.log_k = _speed_point(e) - np.log10(g[1])        # 测光 (透过滤镜, 含滤镜因数)
        if p.filter_factor is not None:
            # T49 摄影师的做法: 测光读数不含滤镜 (外置测光表, 或取下滤镜读数), 拍摄时按公布的滤镜系数 F 增加曝光
            # (开大光圈 / 放慢快门 log2 F 档)。与透过滤镜测光的差别 = 公布系数与该片实际系数之比。
            _m_open = film.exposure_response(st, ref, None, _ref_method)
            g0 = self._expose_lin(np.full((1, 1, 3), GRAY), lambda rgb: _m_open(np.asarray(rgb) * _ill_ref),
                                  compensation=False)[0, 0]
            self.log_k = _speed_point(e) - np.log10(g0[1]) + np.log10(float(p.filter_factor))
        self.layer_cal = np.zeros(3)
        if e.design == "reversal" and isinstance(p.film, str):
            # 有 S0 扩展 (如红外层映射) 时, 它和滤镜一起构成一种独立的乳剂, 需要整体校准
            self.layer_cal = _calibrate_reversal(self) if p.exposure_hook is not None else _material_calibration(e.key, _ref_method)
        self.px_um = 10.0
        # 正像还是负像由化学结果决定, 不由胶片类型决定
        self.polarity = self._polarity()
        self.paper = None
        if self.polarity == "negative":
            if p.paper is not None:
                self.paper = _resolve(p.paper)
            elif e.design == "bw":
                self.paper = _bw_paper()
            else:
                self.paper = _resolve(e.stock.target_print or "kodak_portra_endura")
            self.paper_proc = PROCESSES[self.paper.native_process]
            self.enl_light = spectral.illuminant("TH-KG3") * spectral.enlarger_filtration(np.asarray(p.print_filter))
            self.paper_sens = 10.0 ** self.paper.stock.log_sensitivity
            self.print_k = np.zeros(3)
        transmissive = self.paper is not None and self.paper.stock.kind != "paper"
        self.view_illum = spectral.illuminant("K75P" if transmissive else "D50")
        self.white_xy = spectral.white_xy(self.view_illum)
        if self.paper is not None:
            self._timing()
        self.scanner = None
        if self.polarity == "negative" and p.output == "scan":
            from .scanner import Scanner
            lab_measured = "lab_measured" in p.corrections and p.timing == "frame"
            self.scanner = Scanner(self, p.scanner, p.scan_profile,
                                   self.v.scan_strength if p.scan_color_strength is None else p.scan_color_strength,
                                   self.v.scan_stretch, None if lab_measured else p.output_conditioning,
                                   p.scan_gray_balance, paper_white="paper_white" in p.corrections, shoulder=p.scan_shoulder,
                                   paper_channel="paper_channel" in p.corrections,
                                   shadow_black=LAB_SHADOW_BLACK if "lab_shadow" in p.corrections else None)
            if p.scan_neutral == "film" and not self.scanner.mono:
                g = self.scanner.normalized_density(self._transmittance(self._gray_state(actual_light=False)))[0]
                self.scanner.conversion.gray0 = g - g[1]
            if p.timing != "frame":
                st = self._gray_state(actual_light=(p.timing != "standard"))
                self.scanner.balance(self.scanner.normalized_density(self._transmittance(st))[0], p.mid_gray)
            self._lab_base = None
            if lab_measured and not self.scanner.mono:
                # 固定光号作参照, 逐帧只加实测的颜色偏移 (scan)
                g = self.scanner.normalized_density(self._transmittance(self._gray_state(actual_light=False)))[0]
                # T35: 冲印店扫描影调的整体反差 (灰阶楔实测); 未启用时 stretch=None, 与原来逐位相同
                self.scanner.balance(g, p.mid_gray, stretch=LAB_SCAN_CONTRAST if "lab_contrast" in p.corrections else None)
                if "lab_channel" in p.corrections and e.native_process == "ECN-2" \
                        and any(getattr(s, "developer", None) == "C-41 CD" for s in self.proc.steps):     # T71
                    r = np.asarray(LAB_CHANNEL_CONTRAST, float)
                    self.scanner.timing = replace(self.scanner.timing, M=((1.0 - r) * g, r))
                self._lab_gray, self._lab_base = g, self.scanner.timing

    # ---- S0/S1 ----
    def _map_method(self, illuminant):
        """单一光源路径 (灰卡、scene_lights=None) 的 RGB → 曝光映射: T64 用实测反射光谱训练的映射, 否则重建光谱。"""
        flag = "measured_daylight" if _is_daylight(illuminant) else "measured_artificial"
        return "measured" if flag in self.p.corrections and self.p.lens_filter is None else "spectral"      # 装滤镜时没有收益 (红滤镜略差), 不换

    def _expose_lin(self, rgb, M, compensation=True):
        g = 2.0 ** self.p.exposure_ev if compensation else 1.0
        if "light_exposure" in self.p.corrections:       # T62: 多给的光只乘层曝光, 反射率 (光谱重建的亮度) 不变
            H = np.clip(M(rgb) * g, 1e-9, None)
            rgb = rgb * g
        else:
            rgb = rgb * g if compensation else rgb
            H = film.expose(rgb, M)
        if self.p.exposure_hook is not None:
            H = np.clip(self.p.exposure_hook(rgb, H), 1e-9, None)
        return H

    def _log_exposure(self, H_lin):
        e = self.e
        H = H_lin * 10.0 ** (self.log_k - e.speed_loss + self.layer_cal)
        H = H + 10.0 ** e.fog_exposure                    # 老化潜影灰雾
        return np.log10(H)

    # ---- S2/S3 ----
    def _develop(self, logH, blur_px=0.0):
        return chemistry.run(self.e, self.proc, logH, blur_px, tau_factor=self.v.tau_factor)

    def _transmittance(self, st):
        e = self.e
        dens = st.dye @ self._dye_spectra(st.dye_agent).T + e.stock.base_density
        neutral = (st.silver * e.silver_covering).mean(-1) + 0.3 * st.halide.mean(-1)
        if st.remjet:    # 没有去除的 remjet 残留: 近似为中性灰雾
            neutral = neutral + 0.4
        return 10.0 ** -(dens + neutral[..., None])

    def _dye_spectra(self, agent):
        """染料吸收光谱: 由形成染料的显影剂决定 (交叉冲洗时与设计不同)。"""
        cache = self.__dict__.setdefault("_dye_cache", {})
        if agent not in cache:
            e = self.e
            cache[agent] = chemistry.dye_spectra(e.stock.dye_density, WAVELENGTHS, chemistry.native_dye_agent(e),
                                                 agent, self.v.dye_shift_nm, self.v.dye_broaden,
                                                 self.v.dye_shift_other_nm)
        return cache[agent]

    def _transmittance_base(self):
        """未曝光片头 (片基 + 遮罩 + 残留 remjet) 的透射率, 扫描仪用它去片基。"""
        z = np.zeros((1, 3))
        st = chemistry.FilmState(latent=None, halide=z, silver=z, dye=z, coupler=None,
                                 remjet=self.e.remjet and not any(isinstance(s, chemistry.RemjetRemoval)
                                                                  for s in self.proc.steps))
        return self._transmittance(st)[0]

    def _polarity(self):
        lo = self._develop(self._log_exposure(np.full((1, 3), 1e-4)))
        hi = self._develop(self._log_exposure(np.full((1, 3), 5.0)))
        t = lambda s: self._transmittance(s).mean()
        return "negative" if t(hi) < t(lo) else "positive"

    # ---- S4/S5/S6 ----
    def _view(self, st):
        T = self._transmittance(st)
        if self.paper is None:
            xyz = spectral.spectrum_to_xyz(T, self.view_illum)
            white = spectral.spectrum_to_xyz(10.0 ** -self.e.stock.base_density, self.view_illum)
            return xyz / white[1]
        Hp = T @ (self.enl_light[:, None] * self.paper_sens)
        self._last_Hp = Hp.reshape(-1, 3)[0].copy()
        pts = np.asarray(self.p.printer_points) * PRINTER_POINT
        logHp = np.log10(np.clip(Hp, 1e-12, None)) + self.print_k + pts
        pst = chemistry.run(self.paper, self.paper_proc, logHp)
        ps = self.paper.stock
        dens = pst.dye @ ps.dye_density.T + ps.base_density + (pst.silver * self.paper.silver_covering).mean(-1)[..., None]
        R = 10.0 ** -dens
        xyz = spectral.spectrum_to_xyz(R, self.view_illum)
        white = spectral.spectrum_to_xyz(10.0 ** -ps.base_density, self.view_illum)
        return xyz / white[1]

    def view_xyz(self, st, chunk=1 << 18):
        """S3 → S6, 分块计算。返回相对 (相纸白 / 片基 = 1) 的 XYZ。"""
        shape = st.dye.shape
        n = int(np.prod(shape[:-1]))
        if n <= chunk:
            return self._view(st)
        flat = lambda a: a.reshape(-1, 3)
        out = np.empty((n, 3))
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            sub = chemistry.FilmState(latent=None, halide=flat(st.halide)[sl], silver=flat(st.silver)[sl],
                                      dye=flat(st.dye)[sl], coupler=None, remjet=st.remjet,
                                      dye_agent=st.dye_agent)
            out[sl] = self._view(sub)
        return out.reshape(shape)

    def _gray_state(self, actual_light=False, rgb=None):
        """灰卡 (或任意 rgb) 的冲洗结果。actual_light=True: 用实际拍摄光源。"""
        if rgb is None:      # 灰卡: 参考光源下 M_ref 接收反射率; 拍摄光下是灰卡在相机中的颜色
            rgb = np.full((1, 3), GRAY) * (self._ill_scene if actual_light else 1.0)
        rgb = np.asarray(rgb, float).reshape(1, 3)
        H = self._expose_lin(rgb, self.M if actual_light else self.M_ref)
        if getattr(self, "halo", None) is not None:
            # 大面积均匀区域也会接收到自身的光晕 (整个光环的能量), 冲印店看到的底片包含这部分
            if "gray_halo" in self.p.corrections:
                # 光晕与直接曝光用同一光源 (参考光源下 M_ref 接收的是反射率, 先乘上光源颜色); 总量用画面的多次反射核
                halo = self.halo if actual_light else self._halo_ref()
                src = rgb if actual_light else rgb * self._ill_ref
                H = H + self._halo_source(halo, src) * self._halo_total_multi()
            else:
                H = H + self._halo_source(self.halo, rgb) * self._halo_total()
        return self._develop(self._log_exposure(H))

    def _halo_source(self, halo, rgb):
        """光晕源 (线性 RGB → 三层), 含曝光补偿; T62: 补偿只乘光量。"""
        g = 2.0 ** self.p.exposure_ev
        return halo(rgb) * g if "light_exposure" in self.p.corrections else halo(rgb * g)

    @property
    def _back_reflect(self):
        """片基背面的反射代理; halation_measured 使用未标定的历史实验倍数。"""
        k = HALATION_MEASURED if "halation_measured" in self.p.corrections else 1.0
        return self.e.halation * k

    def _halo_ref(self):
        if not hasattr(self, "_halo_ref_cache"):
            st = self.e.stock
            self._halo_ref_cache = self._halation_response(st, st.reference_illuminant, self.p.lens_filter, self.v,
                                                           self._back_reflect, self._map_method(st.reference_illuminant))
        return self._halo_ref_cache

    def _halo_oblique_densities(self):
        if "halo_oblique" not in self.p.corrections:
            return (0.0, 0.0, 0.0)
        if not hasattr(self, "_halo_oblique_density_cache"):
            self._halo_oblique_density_cache = film.oblique_densities(self.e.stock, self.v)
        return self._halo_oblique_density_cache

    def _halo_oblique_ws(self):
        """按层深度斜程衰减的权重 (T11): 三层同用红感层之上散射的比例 (G/B 光晕本来很小)。
        "halo_layered_perlayer" (T36): 逐层计算 (film.scatter_above_layers: 红层同上, 绿层之上只有蓝层, 蓝层 0)。"""
        if "halo_oblique" not in self.p.corrections or "halo_layered" not in self.p.corrections:
            return (0.0, 0.0, 0.0)
        if not hasattr(self, "_halo_oblique_w_cache"):
            if "halo_layered_perlayer" in self.p.corrections:
                self._halo_oblique_w_cache = film.scatter_above_layers(self.e.stock, self.v)
            else:
                w = film.scatter_above_red(self.e.stock, self.v)
                self._halo_oblique_w_cache = (w, w, w)
        return self._halo_oblique_w_cache

    def _halo_extra(self):
        """T15 光晕核附加项: (三层 return_gain, 压片板反射率)。未启用时为 (None×3, 0)。"""
        if not hasattr(self, "_halo_extra_cache"):
            g = film.return_gain(self.e.stock, self.v) if "halo_return" in self.p.corrections else (None, None, None)
            pl = (PLATE_REFLECTANCE_LAMBERT if self._plate_diffuse() else PLATE_REFLECTANCE) \
                if "halo_plate" in self.p.corrections else 0.0
            self._halo_extra_cache = (g, pl)
        return self._halo_extra_cache

    def _plate_diffuse(self):
        """T36: 压片板按朗伯漫反射 (需同时启用 halo_plate)。"""
        return "halo_plate" in self.p.corrections and "halo_plate_lambert" in self.p.corrections

    def _halation_response(self, *a, **kw):
        """光晕源: 默认 film.halation_response; "halo_transport" (T43) 用输运一致的表 film.halation_response_transport (同接口)。"""
        f = film.halation_response_transport if "halo_transport" in self.p.corrections else film.halation_response
        return f(*a, **kw)

    def _halo_total_multi(self):
        """每层光晕核的总量, 与 film.halation 对画面用的核一致 (红层含多次反射)。"""
        if "halo_transport" in self.p.corrections:          # T43: 输运核 (多次往返已在表内)
            return np.array([film.transport_total(c) for c in range(3)])
        if not hasattr(self, "_halo_total_multi_cache"):
            rho = film.bounce_retention(self.e.stock, self.v)
            densities, ws = self._halo_oblique_densities(), self._halo_oblique_ws()
            g, pl = self._halo_extra()
            self._halo_total_multi_cache = np.array([
                film.layer_halation_kernel(10.0, self.v, rho[c], densities[c], ws[c], g[c], pl, self._plate_diffuse()).sum()
                for c in range(3)])
        return self._halo_total_multi_cache

    def _halo_total(self):
        if "halo_transport" in self.p.corrections:
            return np.array([film.transport_total(c) for c in range(3)])
        if not hasattr(self, "_halo_total_cache"):
            if "halo_oblique" in self.p.corrections:
                g, pl = self._halo_extra()
                self._halo_total_cache = np.array([
                    film.layer_halation_kernel(10.0, self.v, oblique_density=d, oblique_w=w, return_gain=gc, plate=pl,
                                               plate_diffuse=self._plate_diffuse()).sum()
                    for d, w, gc in zip(self._halo_oblique_densities(), self._halo_oblique_ws(), g)])
            else:
                self._halo_total_cache = film.halation_kernel(10.0, base_um=self.v.base_um, forward=self.v.forward).sum()
        return self._halo_total_cache

    def _timing(self, target_rgb=None):
        """冲印店定光号: 调整三层印放曝光, 让目标 (灰卡或整张底片的平均) 印成中性 18% 灰。"""
        import colour
        if self.p.timing == "standard":
            st = self._gray_state(actual_light=False)
        else:
            st = self._gray_state(actual_light=True, rgb=target_rgb)
        self._view(st)
        pc = self.paper.S_nom
        k0 = np.array([self.paper.log_exposure[np.argmax(pc[:, c] > 0.8)] for c in range(3)])
        k0 -= np.log10(self._last_Hp)
        self.print_k = k0

        def resid(v):
            self.print_k = np.asarray(v)
            xyz = self._view(st)[0]
            xy = colour.XYZ_to_xy(np.clip(xyz, 1e-9, None))
            return [(xy[0] - self.white_xy[0]) * 20, (xy[1] - self.white_xy[1]) * 20,
                    np.log10(max(xyz[1], 1e-9) / self.p.mid_gray)]
        least_squares(resid, k0, bounds=(k0 - 3, k0 + 3))

    # ---- 主入口 ----
    def negative(self, rgb_lin):
        """S0–S3: 拍摄并冲洗, 得到底片状态 (FilmState)。"""
        return self.develop_negative(rgb_lin).state

    def develop_negative(self, rgb_lin, *, incident_sources=(), trace=None):
        """S0–S3 → Negative. incident_sources: explicit opt-in spectral-ray replacements.

        Empty sources preserve the historical path. trace optionally exposes S1
        arrays before/after optical transport; these are engine units, not watts.
        """
        p, e = self.p, self.e
        self.light_W = None
        h, w = rgb_lin.shape[:2]
        self.px_um = self.frame_long_mm() * 1000.0 / max(h, w)
        if "camera_glare" in p.corrections:              # T20: 拍摄端 (镜头 / 柔光镜) 眩光, 不属于胶片; 参数 CAMERA_GLARE
            from .optics import lens_glare
            rgb_lin = lens_glare(rgb_lin, self.px_um, **(CAMERA_GLARE_T41 if "camera_glare_t41" in p.corrections
                                                           else CAMERA_GLARE))
        if p.scene_lights == "auto" and p.exposure_hook is None and min(rgb_lin.shape[:2]) >= 32:
            if "light_exposure" in p.corrections:        # T62
                g = 2.0 ** p.exposure_ev
                H, halo_src = self._expose_mixed(rgb_lin)
                H = np.clip(H * g, 1e-9, None)
                halo_src = halo_src * g if halo_src is not None else None
            else:
                H, halo_src = self._expose_mixed(rgb_lin * 2.0 ** p.exposure_ev)
        else:
            if p.camera is not None and not self._scene_daylight:    # T61 / T63: 相机 → 标准观察者 (该光源下); 灰卡标定本来就是标准观察者
                rgb_lin = p.camera.observe(rgb_lin, self._scene_spec, "measured_artificial" in p.corrections)
            H = self._expose_lin(rgb_lin, self.M)
            halo_src = self._halo_source(self.halo, rgb_lin) if self.halo is not None else None
        if p.scene_ev:                                   # T62: 单张多给的光 (冲印店的定光基准不含它)
            if "light_exposure" not in p.corrections:
                raise ValueError("scene_ev 只在 light_exposure (t62_*) 下定义")
            H = H * 2.0 ** p.scene_ev
            halo_src = halo_src * 2.0 ** p.scene_ev if halo_src is not None else None
        if incident_sources:
            if p.exposure_hook is not None:
                raise ValueError('Explicit incident spectra cannot be combined with exposure_hook')
            from .incident import apply_incident
            H, halo_src = apply_incident(self, H, halo_src, incident_sources)
        if trace is not None:
            trace['direct_exposure'] = H.copy()
            trace['halo_source'] = None if halo_src is None else halo_src.copy()
        if "emulsion_mtf" in p.corrections:              # T41: 乳剂正面散射按 Kodak 5219 官方 MTF (逐层指数 PSF)
            H = film.emulsion_scatter_kodak(H, self.px_um)
        else:
            H = film.emulsion_scatter(H, self.px_um)
        if trace is not None:
            trace['scattered_exposure'] = H.copy()
        if halo_src is not None and "halo_transport" in p.corrections:     # T43: 输运一致的光晕核
            H = np.clip(film.halation_transport(H, halo_src, self.px_um), 1e-9, None)
        elif halo_src is not None:
            H = film.halation(H, halo_src, self.px_um, self.v, film.bounce_retention(e.stock, self.v),
                              oblique_densities=self._halo_oblique_densities(), oblique_ws=self._halo_oblique_ws(),
                              return_gains=self._halo_extra()[0], plate=self._halo_extra()[1],
                              plate_diffuse=self._plate_diffuse())
            H = np.clip(H, 1e-9, None)                   # 曝光量物理上非负
        logH = self._log_exposure(H)
        if trace is not None:
            trace['total_exposure'] = H
        st = self._develop(logH, blur_px=12.0 / self.px_um)
        self._agitation(st)
        if "grain_silver" in p.corrections:              # T45: 银盐物理颗粒
            self._grain_silver(st)
        else:
            self._grain(st)
        self.state = st
        return Negative(film=e, state=st, spectral=self._transmittance, log_exposure=logH,
                        light_weights=self.light_W, light_mix=getattr(self, "light_mix", None) if self.light_W is not None
                        else None, base=self._transmittance_base())

    def _expose_mixed(self, rgb):
        """S0/S1: 按区域估计光源类别, 用各类真实光源光谱计算曝光与光晕源, 按软权重混合。"""
        from scipy.ndimage import zoom
        from . import lights
        e, p = self.e, self.p
        h, w = rgb.shape[:2]
        f = max(1, int(max(h, w) / 400))                     # 在低分辨率上估计照明 (照明是低频的)
        small = rgb[::f, ::f]
        scale = 0.08 * max(small.shape[:2])
        ill = lights.illumination_map(small, scale)
        W = lights.class_weights(ill, feas=lights.feasibility(small, scale))
        self.light_W = W_small = W
        W = zoom(W, (h / W.shape[0], w / W.shape[1], 1), order=1)[:h, :w]
        members = lights.pick_members(self.v.frame_seed)
        if p.light_member == "nearest":
            members = lights.nearest_members(ill, W_small)
        H = np.zeros(rgb.shape)
        src = np.zeros(rgb.shape) if self.halo is not None else None
        self.light_mix = {}
        for k, c in enumerate(lights.classes()):
            wk = W[..., k]
            share = float(wk.mean())
            self.light_mix[c.name] = (members[c.key][0], share)
            if share < 0.003:
                continue
            spec = members[c.key][1]
            method = "spectral" if c.key == "daylight" else \
                ("linear_wp" if "linear_white" in p.corrections else "linear")   # 见 tools/check_lights.py
            if method != "spectral" and "xyz_exposure" in p.corrections:
                method += "_xyz"                                                  # T16 诊断: 三层都在 XYZ 里
            elif method != "spectral" and "blue_xyz" in p.corrections:
                method += "_bxyz"                                                 # T16: 蓝层在 XYZ 里非负映射
            if ("measured_daylight" if c.key == "daylight" else "measured_artificial") in p.corrections \
                    and p.lens_filter is None:                                        # T64
                method = "measured"
            x = rgb if p.camera is None or c.key == "daylight" else \
                p.camera.observe(rgb, spec, "measured_artificial" in p.corrections)      # T61 / T63
            H += wk[..., None] * film.expose(x, film.exposure_response(e.stock, spec, p.lens_filter, method))
            if src is not None:
                src += wk[..., None] * self._halation_response(e.stock, spec, p.lens_filter, self.v,
                                                               self._back_reflect, method)(x)
        return np.clip(H, 1e-9, None), (np.clip(src, 0, None) if src is not None else None)

    def scan(self, st, chunk=1 << 17, trace=None):
        """S4': 扫描底片 (Negative 或 FilmState) → 线性 sRGB。trace: dict 时记录各级中间量
        (Dn, 定光 PrintTiming, 相纸密度在 to_rgb 里不单独保留)。"""
        sc = self.scanner
        neg = st if isinstance(st, Negative) else Negative(self.e, st, self._transmittance)
        shape = neg.shape
        # S4a + S4b: 光学测量 → 去片基 / 印放密度 / 档案 (按块, 直接积分到扫描通道)
        Dn = neg.measure(sc.normalized_density, chunk)
        Dn = self._scan_psf(Dn).reshape(-1, 3)
        # S4c: 定光
        if self.p.timing == "frame" and getattr(self, "_lab_base", None) is not None:
            # 实测的冲印店颜色处理 (LAB_MEASURED_COLOUR): 固定光号 + 按整帧平均密度的偏色给颜色偏移
            v = Dn[np.all(np.isfinite(Dn), -1)].mean(0) - self._lab_gray
            (aR, kR), (aB, kB) = LAB_MEASURED_COLOUR["R"], LAB_MEASURED_COLOUR["B"]
            t0 = self._lab_base
            off0, r0 = t0.M if t0.M is not None else (np.zeros(3), np.ones(3))
            d = np.array([aR - kR * (v[0] - v[1]), 0.0, aB - kB * (v[2] - v[1])])
            sc.timing = replace(t0, M=(np.asarray(off0) + d, r0))
        elif self.p.timing == "frame":           # 按整张底片的 LATD 自动校正 (亮度校正有上限)
            # 不做逐张校正时的平衡 = 扫描仪档案的标准: 胶片在其设计光源下 (灯光片 3200K) 的中灰。
            # 冲印店不知道场景用的什么光; RAW 的日光白平衡与此无关。
            gray = sc.normalized_density(self._transmittance(self._gray_state(actual_light=False)))[0]
            # 数码冲印机按整张底片的平均密度 (密度直方图) 定亮度; 夜景底片大部分接近片基, 平均密度很低
            # → 冲印店提亮, 但有上限。按"正常场景印成正常"标定, 正常场景的平均密度比灰卡低 LATD_NORMAL。
            Dt = Dn
            pre = getattr(neg.state, "prescan_silver", None)
            if pre is not None:
                # T47: 冲印店按低分辨率预扫的密度直方图定光 (颗粒在预扫里平均掉); 显式银粒在 8.69 µm 像素上
                # 的逐像素起伏会拉宽直方图两端、改变自动反差, 所以定光用显影化学给出的无颗粒银密度
                from .chemistry import FilmState
                s0 = neg.state
                ps = FilmState(latent=None, halide=s0.halide, silver=pre, dye=s0.dye, coupler=None, remjet=s0.remjet,
                               dye_agent=s0.dye_agent)
                Dt = self._scan_psf(Negative(self.e, ps, self._transmittance).measure(sc.normalized_density, chunk))
                Dt = Dt.reshape(-1, 3)
            sc.balance_frame(Dt, gray, self.p.mid_gray, density_limit=self.v.latd_limit, latd_normal=LATD_NORMAL)
        if trace is not None:
            trace["Dn"] = Dn.reshape(*shape, 3).copy()
            trace["timing"] = sc.timing
        # S4d + S4e: 数字相纸 → 输出调整
        out = sc.to_rgb(Dn).reshape(*shape, 3)
        lab = self.scan_spatial_lab()
        if lab is not None and out.ndim == 3:
            # S4f (T51): 传感器孔径 + 冲印店软件的亮度 USM / 色度降噪
            from .scanning import spatial
            out = spatial.apply(out, lab, self.px_um, mono=sc.mono)
        return out

    def frame_long_mm(self):
        """底片画面长边 (mm): Params.film_format 设定时取画幅 (T53), 否则 Params.frame_width_mm。"""
        if self.p.film_format is None:
            return self.p.frame_width_mm
        return FILM_FORMATS[self.p.film_format][0]

    def scan_spatial_lab(self):
        """T51: 启用 "scan_spatial" 时该冲印店的空间传递 (scanning.spatial.LabSpatial), 否则 None。
        T53: 设了 Params.film_format 时, 传感器孔径 (冲印店 35 mm 的像素间距) 按画幅长边 / 36 mm 换算 (同一输出像素数)。"""
        if "scan_spatial" not in self.p.corrections:
            return None
        from .scanning import spatial
        name = self.p.scan_spatial or SCAN_SPATIAL_LAB or SCAN_SPATIAL_BY_SCANNER.get(self.p.scanner)
        lab = spatial.LABS[name]
        L = self.frame_long_mm()
        if self.p.film_format is not None and L != 36.0:
            lab = replace(lab, pitch_um=lab.pitch_um * L / 36.0, name=f"{lab.name} ({self.p.film_format})")
        return lab

    def _scan_psf(self, Dn):
        lab = self.scan_spatial_lab()
        if lab is not None:
            # T51: 扫描光学点扩散用该冲印店的实测 σ (输出像素; 透射率上高斯)
            if Dn.ndim == 3 and lab.optics_px >= 0.1:
                from scipy.ndimage import gaussian_filter
                sp = lab.optics_px
                T = gaussian_filter(10.0 ** -np.nan_to_num(Dn, nan=0.0), (sp, sp, 0))
                Dn = np.where(np.isfinite(Dn), -np.log10(np.clip(T, 1e-12, None)), Dn)
            return Dn
        if "scan_psf" in self.p.corrections and Dn.ndim == 3 and SCAN_PSF_UM / self.px_um >= 0.3:
            # T45: 扫描镜头 / 传感器的点扩散, 在透射率上 (扫描仪测的是透过的光)
            from scipy.ndimage import gaussian_filter
            sp = SCAN_PSF_UM / self.px_um
            T = gaussian_filter(10.0 ** -np.nan_to_num(Dn, nan=0.0), (sp, sp, 0))
            Dn = np.where(np.isfinite(Dn), -np.log10(np.clip(T, 1e-12, None)), Dn)
        return Dn

    def render_xyz(self, rgb_lin):
        p, e = self.p, self.e
        h, w = rgb_lin.shape[:2]
        self.px_um = self.frame_long_mm() * 1000.0 / max(h, w)
        if self.paper is not None and p.timing == "frame":
            # 自动冲印机测整张底片的平均密度 (LATD), 以此定光
            lin = np.clip(rgb_lin.reshape(-1, 3), 1e-4, None)
            avg = np.exp(np.log(lin).mean(0))
            avg *= GRAY / (avg @ np.array([0.2126, 0.7152, 0.0722]))
            self._timing(avg / 2.0 ** p.exposure_ev)
        return self.view_xyz(self.negative(rgb_lin))

    def render(self, rgb_lin):
        """→ 线性 sRGB (D65)。负片默认经扫描仪输出, 其余经相纸 / 透射观看。"""
        if self.scanner is not None:
            return self.scan(self.negative(rgb_lin))
        return spectral.xyz_to_srgb(self.render_xyz(rgb_lin), self.white_xy)

    def _grain(self, st):
        """颗粒: 成像银的离散性。σ 按 datasheet 惯例 (48µm 孔径, Selwyn 定律) 换算到像素。
        染料云跟随银颗粒 → 加在染料上; 黑白则加在银上。"""
        if self.p.grain <= 0 or st.image_silver is None:
            return
        e = self.e
        iso = _iso(e)
        rms48 = 0.0038 * np.sqrt(iso / 100.0) * (1.6 if e.design == "reversal" else 1.0) \
            * (1.4 if e.design == "bw" else 1.0) * st.grain_factor * self.p.grain
        # RMS 颗粒度按 48 µm 直径圆孔径测得; 等面积正方形边长 √(π·24²) = 42.5 µm
        sigma = rms48 * (42.5 if "grain_aperture" in self.p.corrections else 48.0) / self.px_um
        blur = (1.0 + iso / 100.0) / self.px_um
        rng = np.random.default_rng(self.v.frame_seed)
        from scipy.ndimage import gaussian_filter
        tgt = st.dye if e.has_couplers and np.any(st.dye > 0) else st.silver
        for c in range(3):
            n = rng.standard_normal(tgt.shape[:2])
            if blur > 0.35:
                n = gaussian_filter(n, blur)
                n /= n.std() + 1e-9
            d = np.clip(tgt[..., c], 0, None)
            sat = np.clip(1 - d / (e.halide_cap[c] * 1.05), 0.05, 1)
            tgt[..., c] = np.clip(tgt[..., c] + n * sigma * np.sqrt(d * sat), 0, None)

    def _grain_silver(self, st):
        """颗粒 (T45): 每层卤化银晶体按光子统计显影, 每个显影晶体一团染料云 (黑白: 银粒), 叠加成密度场。
        参数取自胶片档案 (materials.grain_spec); 均值仍为显影化学给出的染料 / 银量。"""
        if self.p.grain <= 0 or st.image_silver is None:
            return
        from . import grain
        from .materials import grain_spec, grain_spec_t46
        if "grain_t47" in self.p.corrections and self.e.design == "bw":
            # T47: 黑白片的显式银粒 (晶体在连续坐标中撒下、按曝光显影、原位生成银丝团, 透射率域积分到像素)
            from .materials import silver_spec, silver_fog_offset
            sp = silver_spec(self.e, self.proc.name)
            if self.p.grain_scale != 1.0:                # T53 颗粒粗细 (晶体、银丝团、成团半径 ×k; 投影遮光截面守恒)
                sp = grain.scale_silver(sp, self.p.grain_scale)
            off = silver_fog_offset(self.e, sp)
            st.prescan_silver = st.silver.copy()             # 冲印店预扫 (定光) 看到的无颗粒密度, 见 scan()
            st.silver -= off
            grain.apply_silver(self.e, sp, st, self.px_um, self.v.frame_seed, strength=self.p.grain)
            st.silver += off
            return
        # T46: 晶体群由该胶片的公开物理量 + 通用常数推导, 最后一步 (染料云 / 银丝团) 随机且随冲洗工艺
        spec = grain_spec_t46(self.e, self.proc.name) if "grain_t46" in self.p.corrections else grain_spec(self.e)
        if self.p.grain_scale != 1.0:                    # T53 颗粒粗细 (晶体、染料云 ×k; 每亚群密度守恒)
            spec = grain.scale_grain(spec, self.p.grain_scale)
        rng = np.random.default_rng(self.v.frame_seed)
        grain.apply(self.e, spec, st, self.px_um, rng, strength=self.p.grain)

    def _agitation(self, st):
        """冲洗时搅拌不均: 显影液在片面上的补充不完全均匀 → 低频 (毫米级) 的密度起伏。"""
        a = self.v.agitation_density
        if a <= 0 or st.dye.ndim < 3 or min(st.dye.shape[:2]) < 32:
            return
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(self.v.frame_seed + 7)
        s = 4000.0 / self.px_um
        # 按滤波后白噪声的理论标准差 1/(2√π·σ) 归一 (不用样本标准差: 画面小于起伏尺度时
        # 样本几乎是常数, 除以它会把均值放大成巨大的偏移)
        n = gaussian_filter(rng.standard_normal(st.dye.shape[:2]), s, mode="wrap") * (2.0 * np.sqrt(np.pi) * s) * a
        tgt = st.dye if np.any(st.dye > 0) else st.silver
        tgt *= np.clip(1.0 + n, 0.0, None)[..., None]

    def describe(self):
        """把整条物理链条写出来 (含冲洗日志与印放光号)。"""
        st = self._gray_state()
        lines = [f"胶片: {self.e.name}  ({self.e.design}, 原生工艺 {self.e.native_process})",
                 f"冲洗: {self.proc.name}"] + [f"  · {l}" for l in st.log]
        v = self.v
        if self.p.roll is not None:
            lines.append(f"第 {self.p.roll} 卷 / 第 {self.p.frame} 张: 片基 {v.base_um:.0f}µm, "
                         f"冲洗偏差 τ×{v.tau_factor:.3f} (时间 {v.dev_time_factor:.3f}, 温度 {v.dev_temp_offset:+.2f}°C, "
                         f"药液 {v.activity_factor:.3f})")
        if getattr(self, "light_mix", None):
            mix = ", ".join(f"{k}({n}) {v:.0%}" for k, (n, v) in self.light_mix.items() if v >= 0.01)
            lines.append(f"场景照明估计: {mix}")
        lines.append(f"成像: {'负像' if self.polarity == 'negative' else '正像'}")
        if self.scanner is not None:
            lines.append(self.scanner.describe())
        elif self.paper is not None:
            try:
                ref = _reference_timing(self.e.key, self.paper.key)
            except FileNotFoundError:   # 派生材料没有标准底片可比
                ref = None
            if ref is None:             # 例: 反转片走负片工艺, 没有"标准底片"可比
                ref = self.print_k
            pts = 25 + (self.print_k - ref) / PRINTER_POINT
            lines.append(f"印放: {self.paper.name}, 光号 R{pts[0]:.0f} G{pts[1]:.0f} B{pts[2]:.0f} (标准底片 = 25-25-25)")
        else:
            lines.append("观看: 透射 (灯箱 / 放映)")
        return "\n".join(lines)


def _is_daylight(illuminant):
    return re.fullmatch(r"D\d+", str(illuminant)) is not None


@lru_cache(maxsize=None)
def _bw_paper():
    from .materials import bw_paper
    return bw_paper()


def _solve_neutral(eng):
    import colour

    def resid(v):
        eng.layer_cal = np.asarray(v)
        xyz = eng._view(eng._gray_state())[0]
        xy = colour.XYZ_to_xy(np.clip(xyz, 1e-9, None))
        return [(xy[0] - eng.white_xy[0]) * 20, (xy[1] - eng.white_xy[1]) * 20,
                np.log10(max(xyz[1], 1e-9) / 0.18)]
    eng.layer_cal = np.zeros(3)
    return least_squares(resid, np.zeros(3), bounds=([-1.5] * 3, [1.5] * 3)).x


def _calibrate_reversal(eng):
    eng.paper = None
    eng.view_illum = spectral.illuminant("D50")
    eng.white_xy = spectral.white_xy(eng.view_illum)
    ev = eng.p.exposure_ev
    eng.p.exposure_ev = 0.0
    try:
        return _solve_neutral(eng)
    finally:
        eng.p.exposure_ev = ev


@lru_cache(maxsize=None)
def _material_calibration(key: str, method: str = "spectral"):
    """反转片材料校准: 标准 E-6、参考光源下, 求三层的曝光偏移让中灰中性 (只做一次)。"""
    eng = Engine.__new__(Engine)
    eng.p = Params(film=emulsion(key), grain=0, roll=None)
    eng.e = e = emulsion(key)
    eng.proc = PROCESSES[e.native_process]
    eng.v = variation.NOMINAL
    from . import lights
    _m = film.exposure_response(e.stock, e.stock.reference_illuminant, None, method)
    _ill = lights.light_rgb(spectral.illuminant(e.stock.reference_illuminant))
    eng.M_ref = eng.M = lambda rgb: _m(np.asarray(rgb) * _ill)
    g = film.expose(np.full((1, 3), GRAY), eng.M_ref)[0]
    eng.log_k = _speed_point(e) - np.log10(g[1])
    eng.paper = None
    eng.view_illum = spectral.illuminant("D50")
    eng.white_xy = spectral.white_xy(eng.view_illum)
    return _solve_neutral(eng)


def _frame_levels(rgb, strength, black_pct=0.5, white_pct=99.5, white_min=0.6,
                  black_out=0.003, white_out=0.92):
    """扫描仪的自动设置把每张的暗部侧与高光侧放进输出范围 (Fuji: 高光与暗部的灰阶做非线性处理,
    把整张的影调范围放进相纸的再现范围)。在线性光里做黑点 / 白点 (同色阶), 三通道相同:
    加深黑、提亮偏暗的高光, 而不像提高反差那样同时放大饱和度与噪声。
    暗部侧 (最暗 black_pct%) → black_out; 高光侧 (white_pct%, 不低于 white_min, 免得把很暗的
    底片拉成白天) → white_out。冲印店扫描的黑不是 0、高光侧也留有余量不截断 (真实 800T 扫描:
    最暗 1% 的 8 位码值中位数约 10, 很少有大面积截断的白)。力度 strength 在范围内随机。"""
    Y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    ok = np.isfinite(Y)
    b, w = np.percentile(Y[ok], [black_pct, white_pct])
    w = min(max(w, white_min), 1.0)
    b0 = (1 - strength) * black_out + strength * max(b, 0.0)    # 输入中被映射到 black_out 的亮度
    lo = b0 + (black_out - b0)                                   # = black_out (仅为可读)
    hi = (1 - strength) * white_out + strength * white_out      # 高光侧的目标
    w0 = (1 - strength) * hi + strength * w                      # 输入中被映射到 hi 的亮度
    return lo + (rgb - b0) * (hi - lo) / max(w0 - b0, 1e-3)


@lru_cache(maxsize=None)
def _reference_timing(film_key: str, paper_key: str):
    paper = _bw_paper() if paper_key == "bw_paper" else paper_key
    eng = Engine(Params(film=film_key, paper=paper, grain=0, roll=None))
    return eng.print_k.copy() if eng.paper is not None else None
