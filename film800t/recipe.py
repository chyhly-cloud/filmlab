"""800T 的层叠与材料常数 (T73)。

配方: US 6,815,153 B2 (Eastman Kodak) 多层样品 200 —— 高速、钨丝灯平衡、ECN 原底片, 三醋酸纤维素片基, 背面碳层 (800T 已除去), 专利实测
ISO 830、绿层 48 µm 颗粒度 11.24。它不是 5219 的配方, 是同一厂家同一类产品的公开配方。
每个数注明来源: [P] 专利原文, [L] 文献 / 手册, [O] 柯达 5219 官方数据表, [A] 没有直接数据的假设 (检验时要给出敏感度)。"""
from dataclasses import dataclass, field

import numpy as np

M_AG, M_AGBR, RHO_AGBR = 107.868, 187.77, 6.473           # g/mol, g/mol, g/cm³ [L]
RHO_GEL, RHO_ORG, SOLVENT = 1.35, 1.05, 1.0               # 干明胶密度 [L]; 成色剂与油相密度 [L]; 高沸点溶剂 ÷ 成色剂 [A]
N_BASE, BASE_UM = 1.48, 130.0                             # 三醋酸纤维素折射率 [L]; 片基厚 (与 filmlab 相同)
SIG_D = 0.30                                              # 平板晶体直径的对数标准差 [A] (现代单分散平板乳剂 0.2–0.4)
SHRINK = 8.0                                              # 湿涂层厚 ÷ 干层厚, 决定晶体有多平 [A]
DYE_F, DYE_ORIENT = 1.0, 1.5                              # 振子强度 [L, 花青染料 0.9–1.2]; 跃迁矩平躺在晶面上 → 相对各向同性 ×1.5 [L]
MOL_DYE = [(2.1, .09, 1.3), (1.9, .139, .9), (2.0, .08, 1.4), (1.7, .145, .85), (1.7, .15, .9)]          # 直径, 厚, 毫摩尔 / mol Ag [P, US 5,302,499 的红、绿平板乳剂]
LAYERING = {"R": 1.38, "G": 1.38, "B": 1.0, "": 1.0}      # 染料分层的吸收增益: 5219 的红、绿层都用 [O, 柯达 5219 数据表与 5203 技术背景]; 增益 [P, US 6,143,486 表 IV–VI 平板乳剂 7 个实测的平均]
DYE_MW = 750.0                                            # [A] 只用于核对样品 200 的毫克数, 不进计算
GREEN_DYE = [(0.55, .12, 661.0), (0.78, .12, 776.0), (1.35, .132, 633.0), (2.25, .125, 550.5), (1.30, .128, 603.5), (1.16, .123, 603.5), (2.5, .127, 550.5)]  # 直径, 厚, mg / mol Ag [P] 乳剂 A–D, F, G, J


@dataclass(frozen=True)
class Crystal:
    name: str
    record: str          # R / G / B; "" = 不成像
    D: float             # 等效圆直径 (µm)
    t: float             # 厚 (µm); 0 = 三维晶体 (按球处理)
    ag: float            # 银 g/m²
    iodide: float        # 摩尔分数


@dataclass(frozen=True)
class Layer:
    name: str
    gel: float                                   # 明胶 g/m²
    organic: float = 0.0                         # 成色剂等 g/m² (不含溶剂)
    crystals: tuple = field(default_factory=tuple)
    filter: str = ""
    mask: tuple = ()                             # (种类 "M" 品色遮罩 / "Y" 黄色遮罩, 用量 g/m²): 带色成色剂, 曝光时就在片子里

    @property
    def um(self):
        return self.gel / RHO_GEL + self.organic * (1 + SOLVENT) / RHO_ORG + sum(c.ag for c in self.crystals) * M_AGBR / M_AG / RHO_AGBR


STACK = (                                        # 自上而下 [P]
    Layer("保护层", .873),
    Layer("紫外层", .861, .13, (Crystal("Lippmann", "", .06, 0, .215, 0),)),
    Layer("快黄", 1.62, .392, (Crystal("快黄-三维", "B", 1.71, 0, 1.075, .105), Crystal("快黄-平板", "B", 2.6, .13, .215, .04))),
    Layer("慢黄", 1.59, .66, (Crystal("慢黄-大", "B", 2.61, .13, .626, .04), Crystal("慢黄-中", "B", 1.5, .13, .136, .04), Crystal("慢黄-小", "B", .70, .13, .115, .04))),
    Layer("黄滤光层", .592, .13, filter="yellow"),
    Layer("快品", 1.18, .103, (Crystal("快品", "G", 2.5, .127, .861, .045),), mask=("Y", .019)),
    Layer("中品", 1.21, .165, (Crystal("中品", "G", 1.30, .128, .968, .03),), mask=("Y", .048)),
    Layer("慢品", .915, .355, (Crystal("慢品", "G", .55, .12, .592, .03),), mask=("Y", .129)),
    Layer("隔层", .915, .065),
    Layer("快青", 1.29, .164, (Crystal("快青", "R", 2.18, .122, .807, .045),), mask=("M", .010)),
    Layer("中青", 1.40, .179, (Crystal("中青", "R", 1.16, .124, .968, .037),)),
    Layer("慢青", 1.70, .347, (Crystal("慢青", "R", .90, .11, .699, .024),), mask=("M", .011)),
)


SUBMICRON = {"慢青": ("R", (.45, .225), .024), "慢品": ("G", (.275, .1375), .03), "慢黄": ("B", (.35, .175), .04)}          # 5219 的亚微米晶体: 该层最小晶体直径的 1/2、1/4 [O 只说存在; 尺寸规则 A], 三维


def stack_5219(silver, fast=(1.0, 1.0, 1.0)):
    """样品 200 + 亚微米慢晶体 (silver: dict 层名 → 两种的银 g/m²), 三个快层的晶体直径 × fast (R G B)。数值由官方 ECN-2 特性曲线反推 (identify.py)"""
    from dataclasses import replace
    out = []
    for l in STACK:
        c = l.crystals
        if l.name in SUBMICRON: q, d, i = SUBMICRON[l.name]; c = c + tuple(Crystal(f"亚微米{q}{k + 1}", q, d[k], 0, float(silver[l.name][k]), i) for k in range(2))
        if l.name.startswith("快"): c = tuple(replace(x, D=x.D * fast["RGB".index(x.record)]) for x in c)
        out.append(replace(l, crystals=c))
    return tuple(out)


def n_gel(lam):
    """干明胶 [L]: 589 nm 处 1.54, 弱色散"""
    return 1.5245 + .0053 / lam ** 2


def n_agbr(lam):
    """溴化银, Schröter 1931 [L] (0.495–0.67 µm 实测, 以外按同一公式外推); 碘化物 2–5% 的影响 (约 +0.02) 不计"""
    x = lam ** 2; q = .452505 + .09939 * x / (x - .070537) - .00015 * x
    return np.sqrt((1 + 2 * q) / (1 - q))


def alpha_intrinsic(lam, iodide):
    """碘溴化银本身在蓝光的吸收 (1/µm)。[A] 量级按溴化银吸收边与碘化物使其红移的方向给出; 只影响蓝层, 不影响红、绿层与光晕"""
    a0 = np.interp(lam * 1000 - 300 * iodide, [380, 400, 420, 440, 460, 480, 500], np.log([.3, .1, .035, .01, .0025, .0004, 1e-6]))
    return float(np.exp(a0))


def _per_nm2(D, t, mmol):
    return mmol * 1e-3 * 6.022e23 / (M_AGBR / RHO_AGBR * (2 / t + 4 / D) * 1e4 * 1e14)


def dye_per_nm2():
    """晶面上每 nm² 的第一层增感染料分子数: 专利直接给毫摩尔数的五种乳剂"""
    q = [_per_nm2(*x) for x in MOL_DYE]; return float(np.mean(q)), float(np.std(q))


def number_density(c: Crystal):
    """每 µm² 胶片上的晶体数"""
    v = c.ag * M_AGBR / M_AG / RHO_AGBR          # µm³ / µm²
    return v / (c.t * np.pi / 4 * c.D ** 2 * np.exp(SIG_D ** 2)) if c.t else v / (np.pi / 6 * c.D ** 3)


def summary():
    print("增感染料 %.2f ± %.2f 个 / nm² (样品 200 的毫克数按分子量 %g 折合 %.2f)" % (*dye_per_nm2(), DYE_MW, np.mean([_per_nm2(D, t, mg / DYE_MW) for D, t, mg in GREEN_DYE])))
    for l in STACK: print(f"{l.name:6s} {l.um:5.2f} µm", "; ".join(f"{c.name} {c.D}×{c.t or '球'}: {number_density(c):.3f} 颗/µm², 覆盖 {number_density(c) * np.pi / 4 * c.D ** 2 * (np.exp(SIG_D ** 2) if c.t else 1):.2f} 层" for c in l.crystals))
    print("乳剂总厚 %.1f µm" % sum(l.um for l in STACK))
