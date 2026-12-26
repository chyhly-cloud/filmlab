# filmlab: 基于光化学过程的色彩科学系统

**颜色不是调出来的，是按照胶片的感光、显影、冲洗、印放、观看过程计算出来的。**

换一种胶片 = 换一组材料参数；换一种冲洗 = 换一串化学步骤；计算规则永远是同一套。
给一张照片（RAW、JPEG、HEIC、TIFF、PNG），选一种胶片，得到这卷胶片经曝光、显影、冲印店扫描（或放大机印放）之后的样子。

所以"交叉冲洗""漂白旁路""推冲""CineStill"在这里都不是特效，只是把某种材料放进了某个流程。

---

## 1. 七个物理阶段

| 阶段 | 物理量 | 代码 |
|---|---|---|
| **S0 场景** | 光谱 (380–780nm)。RAW → 场景线性光 → 基光谱重建。可扩展近红外估算 | `rawio.py` `spectral.py` |
| **S1 曝光** | 每层乳剂 log H = ∫ 场景 × 光源 × 镜头滤镜 × 光谱感光度。按包装 ISO 测光；乳剂散射、光晕（取决于防光晕层 / remjet）；夜景按区域识别灯的种类，用真实光源光谱；过期胶片的灰雾曝光与感光度损失 | `film.py` `engine.py` |
| **S2 冲洗** | 化学步骤序列作用在 卤化银 / 银 / 染料 / 成色剂 上 | `chemistry.py` |
| **S3 底片** | 光谱透射率 = 染料光谱 + 银 (中性) + 残留卤化银 + 片基 / 橙色遮罩 (+ 未去除的 remjet) | `engine.py` |
| **S4 扫描 / 印放** | 默认：冲印店扫描（Frontier / Noritsu：扫描光源与通道、去片基、定光、数字相纸；颜色、黑位、影调、空间传递有实测值，`scanner.py` `scanning/`）。`--print`：放大机 (卤素灯 + KG3 + Durst 分色滤镜) → 相纸三层感光，冲印店按灰卡定**印放光号**；正像：直接观看 | `engine.py` |
| **S5 相纸** | 相纸自己也走化学流程 (RA-4 / 黑白)，得到反射 (拷贝片为透射) 光谱 | `chemistry.py` |
| **S6 观看** | 观看光源 (D50 / 放映氙灯) × CIE 1931 观察者 → XYZ → 显示器 | `spectral.py` |

正像还是负像不由胶片类型决定，而是由化学结果决定 (`Engine.polarity`)。

## 2. 材料库 (`materials.py`)

统一单位：每层的卤化银、银、染料都用"染料当量密度"表示。
datasheet 的特性曲线 = "原生工艺标准冲洗后的染料密度"，由此反推乳剂在其**原生显影液**中的成像银曲线：

| 设计 | 原生工艺 | 成像银 S_nom | 卤化银总量 | 成色剂 |
|---|---|---|---|---|
| 彩色负片 | C-41 | = 染料曲线 | 1.4×Dmax ⚠估计 | 1.4×Dmax ⚠估计 |
| 电影负片 | ECN-2 | = 染料曲线, 有 remjet | 同上 | 同上 |
| 彩色反转片 | E-6 | = Dmax − 染料曲线 (第一显影的负像银) | = Dmax | = Dmax |
| 黑白 | D-76 | = 银密度曲线（10 种片用厂家数据表的曲线与光谱感光度；`bw_pan` / `bw_ortho` 由彩色数据推导） | 1.4×Dmax | 无 |
| 相纸 / 拷贝片 | RA-4 / ECN-2 | = 染料曲线 | — | — |

材料变体：`without_remjet()` (CineStill)、`aged(years)` (过期)、`bw_film(pan/ortho)`、`bw_paper(grade)`。

## 3. 冲洗化学 (`chemistry.py`)

| 步骤 | 作用 |
|---|---|
| `Develop(显影液, 时间, 温度)` | 只显影带潜影的颗粒 (反转浴后则显影全部剩余卤化银)。黑白显影液只生成银；彩色显影液同时生成等量染料，受成色剂限制；DIR 抑制剂只在彩色显影时释放 |
| `Reversal()` | E-6 反转浴：化学灰化剩余卤化银 |
| `Bleach(效率)` | 银 → 卤化银。效率 0 = 漂白旁路 |
| `Fix()` | 溶去卤化银 |
| `RemjetRemoval()` | ECN-2 预浴 |

工艺：C-41、ECN-2、E-6、RA-4、D-76、Rodinal 1+50、HC-110 B、Xtol。`Process.push(n)`、`Process.with_bleach(e)`。

**显影动力学**（τ = 时间比 × 2^(温差/6°C) × 显影液活性比）：
- **彩色显影**：用 Kodak Portra 800 标准 / 推一档 / 推两档实测曲线拟合，密度绕中间调按 τ^1.10 旋转；拟合残差 0.040D（不建模为 0.11–0.17D）。暗部几乎不提速，与实测一致。
- **黑白显影 (含 E-6 第一显影)**：曲线沿曝光轴平移并略增反差。按 Kodak E-6 推冲定义标定（第一显影 +2 分钟 = 一档），在三种反转片上误差 < 0.06 档。

由化学过程自然得到的结果（测试里都有）：
- 正片走 C-41 → 无橙色遮罩的高反差负像 → 印放后青色高光、品红暗部
- 负片走 E-6 → 带橙色遮罩的正像，密且低反差
- 黑白胶片走 C-41 → **空白片**（无成色剂 → 无染料，银又被漂白）
- 漂白旁路 → 银留在片上 → 降饱和、高反差
- 灯光片在日光下拍 → 冲印店定光后基本校正，残留层间交叉偏色

## 4. 标准与校准

| 项目 | 规则 |
|---|---|
| 测光 | 按包装 ISO。负片：中灰在感光点 (灰雾+0.1D) 之上 0.9 logH；反转片：正像 D≈1.0 |
| 印放光号 | 1 光号 = 0.025 logE；标准底片 = 25-25-25。冲印店按**实际拍摄条件下**的灰卡定光号，并在 `describe()` 中报告 |
| 反转片 | 没有冲印店校正。只在标准 E-6、参考光源下做一次**材料校准**（抵消数据误差），之后的一切偏差（交叉冲洗、错误光源、推冲）都保留 |
| 密度计 | Status M (负片) / Status A (正片、相纸)，⚠ 按公开峰值波长的窄带近似（ISO 5-3 原表为付费标准） |
| 颗粒 | 银盐物理：卤化银晶体的尺寸分布 → 光子统计决定哪些显影 → 染料云（彩色）或银丝团（黑白）叠加 → 透过扫描光学。粗细用 `--grain-scale` 调（晶体线性尺寸）或换画幅。独立包 `silvergrain/` 可以单独给照片加颗粒，见 [silvergrain/README.md](silvergrain/README.md) |

## 5. 使用

```bash
pip install -r requirements.txt
python -m filmlab --list                                                  # 胶片、配方、工艺
python -m filmlab 照片.jpg -p kodak_portra_400 -o out.jpg
python -m filmlab 照片.NEF -p cinestill_800t                               # 夜景、灯光片、红色光晕
python -m filmlab 照片.HEIC -p kodak_trix_400@rodinal+w25                  # Tri-X, Rodinal 显影, 25 号红滤镜
python -m filmlab 照片.jpg -p fujifilm_velvia_100 --ev -0.3                # 单张少给 0.3 档
python -m filmlab 照片.jpg -p kodak_portra_400 --over 1                    # 整卷多曝光一档, 冲印店印回正常亮度
python -m filmlab 照片.NEF -p kodak_portra_800 --push 2                    # 推两档 (自动按 EI 3200 曝光)
python -m filmlab 照片.NEF -p fujifilm_velvia_100 --process C-41           # 交叉冲洗
python -m filmlab 照片.NEF -p kodak_vision3_250d --bleach 0                # 漂白旁路
python -m filmlab 照片.jpg -p kodak_gold_200 --format half --grain-scale 1.5   # 半格画幅, 晶体放大 1.5 倍
python -m filmlab 照片.NEF -p kodak_portra_400 --print --points 0 -2 1     # 放大机印相纸, 手动改光号
python -m pytest tests -q
```

```python
from filmlab.develop import develop
r = develop("照片.jpg", "kodak_portra_400", ev=0.3); r.save("out.jpg"); print(r.report())
```

- RAW 按胶片摄影师的中央重点测光曝光，场景光色保留；JPEG 等保留拍摄者的曝光，先反解相机的影调曲线。
- RAW 在人造光下会按每种光源修正相机的颜色偏差：[52 种机型](filmlab/data/camera_sensitivity.json)用实测的光谱敏感度，其他机型由 RAW 自带的颜色矩阵推算；`--no-camera` 关闭（[T61](docs/tasks/T61_CAMERA_SPECTRAL.md)、[T63](docs/tasks/T63_CAMERA_FROM_MATRIX.md)）。
- 想边调边看，用浏览器里的预览页：先 `python3 tools/realtime/bake.py realtime/data`，再 `python3 -m http.server -d realtime 8000`（[T60](docs/tasks/T60_REALTIME.md)）。
- 管线、曝光、光源的规则和依据写在 `filmlab/develop.py` 开头；测量见 [docs/tasks/T57_FILM_ENTRY.md](docs/tasks/T57_FILM_ENTRY.md)。
- 直接使用 `Engine(Params(...))` 时，库的默认值仍是正式基线 `current`（10 月版）；研究代际用 `filmlab.generation.use(名字)` 切换，命令行用 `--generation`。

每次渲染都会打印完整链条：

```
胶片: Kodak Portra 800  (negative, 原生工艺 C-41)
冲洗: C-41 push 2
  · C-41 彩色显影 (CD-4): 4.25 分钟 @ 37.8°C, 显影程度 τ=1.31
  · 漂白: 100% 的银变回卤化银
  · 定影: 溶去卤化银
成像: 负像
印放: Kodak Professional Portra Endura, 光号 R20 G21 B20 (标准底片 = 25-25-25)
```

`filmlab.densitometry.report(Params(...))` 会像冲洗厂的控制条一样，打印一条虚拟灰阶楔的分析密度与密度计读数。

## 6. 验证

- **特性曲线**：20 种胶片在原生工艺下的灰阶楔重现 datasheet 曲线（误差 < 0.02D）；推冲动力学对 Kodak 实测；E-6 推冲 = 一档。
- **CineStill 800T**：预先登记的检验（`tools/eval/CRITERIA.md`）在集合 C 上通过；光晕颜色与 EPFL 的 RAW + 真实扫描配对核对。
- **颗粒**：真实 Noritsu 扫描（RPL）只作留出检验，不参与拟合。
- **相机 JPEG 反解**：未参与统计的相机上，误差从 1.1–2.2 档降到 0.5–0.8 档。
- 极性由化学决定；黑白进 C-41 为空白；漂白旁路保留银；中灰中性、影调单调。

## 7. 估计值与已知局限 (⚠)

1. **负片的卤化银 / 成色剂储量** (1.4×Dmax)：只影响非原生工艺（如负片走 E-6）与推冲上限。负片走 E-6 的结果偏暗偏橙，可信度有限。
2. **显影液活性比**：C-41 / ECN-2 / E-6 第一显影之间的比值是估计值，只影响交叉冲洗。
3. **黑白相纸**没有数字化数据；`bw_pan` / `bw_ortho` 由彩色数据推导（其他黑白片用厂家数据表）。
4. **Status M/A**、过期参数：近似值。
5. **光晕亮度**：RAW 里截断的灯有多亮是未知的，用的是对夜景有效的先验，不是独立测得的亮度（T43）。
6. **颜色**：青、蓝在人造光下平均偏绿约 20°，因灯而异；黄色偏淡（彩度约为真实的 2/3）；青、蓝没有偏艳（T63）。偏绿来自蓝通道：照片分不清是哪种灯管，而胶片蓝层对灯型很敏感；重测冲印店常数和换校正写法都没有改善（T65）。知道灯型时用 `--illuminant` 指定，例如 `FL2`、`FL11`、`LED-B3`。冲印店的颜色只实测过一家（一卷 800T），用到其他彩色负片是外推。
7. **颗粒强度**：800T 约为 EPFL 扫描的 1/2.7（T54）；Tri-X 在很亮的区域偏弱。
8. **相机颜色**：RAW 只在人造光下修正。推算的敏感度在一台相机（G81）的 18 对真实胶片上检验过，平均 ΔE00 降 0.32，夜景互有好坏（T63）；实测的 52 种只经过仿真和 RAW 检查（T61）。深红的蓝层偏多。颜色矩阵特殊的机型和所有 JPEG 没有修正。
   三个数定不出光谱：染料滤片、彩色玻璃一类透射色会失真（红偏洋红、黄偏淡）；青色物体的红层曝光算低约 0.1–0.4（log10）；日光下超出 sRGB 的鲜黄在 Velvia 上偏绿。用实测光谱训练的映射能改善这几项，但会使肤色变差，所以没有采用（T64）。
9. **速度**：参考实现 150 万像素约 25 秒（4 核）。预览页（T60）是同一条管线的查找表版本，平均差 ΔE00 0.13–0.54，不支持 RAW、放大机印相和交叉冲洗。

## 数据与许可
- 胶片 / 相纸光谱数据：[spektrafilm](https://github.com/andreavolpato/spektrafilm)（Andrea Volpato，datasheet 数字化），CC BY-SA 4.0。KG3、Durst 滤镜光谱同源。
- 方法参考 spektrafilm（DIR 曲线反推、印放链路），按其要求本项目采用 GPLv3。
- 冲洗时间：Kodak 公开工艺资料（C-41 3:15 @ 37.8°C，推冲每档 +30 秒；E-6 第一显影 6:00）。
- 黑白片：Kodak、Ilford、Fuji 数据表。相机 JPEG 曲线与测试 RAW：raw.pixls.us（CC0）。
- colour-science。
