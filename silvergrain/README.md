# silvergrain — 银盐颗粒（独立项目）

silvergrain 从第一性原理生成胶片的银盐颗粒：卤化银晶体 → 光子统计显影 → 显影银丝团 / 染料云 → 密度 → 透射率。它可以单独计算颗粒度，也可以给任意照片加颗粒。

- 只依赖 numpy 与 scipy。读写图片另需 Pillow，imageio 可选，用于 16 位 TIFF / PNG。
- **不依赖 filmlab**：包内没有任何 `import filmlab`，测试 `test_no_filmlab_imports` 会检查这一点。整个目录可以原样移到独立仓库。
- filmlab（仓库里的 CineStill 800T 模拟器）反过来依赖本包：`filmlab/grain.py` 只是一层薄接口。
- 本包的物理与数值来自 filmlab 的 T45–T54。T55 只是把它们搬出来，数值没有变，见"检验"一节。

## 1. 物理链

```
 胶片公开物理量 (感光度 EI、设计光源、晶体形态、特性曲线、官方颗粒度)        通用常数 (跨片种, 不按片调)
                         │                                                  η, β (T46 留一), 阈值 r = 4 光子,
                         ▼                                                  T 颗粒厚 0.12 µm, 5219 乳剂结构 λ_ck
 ① 卤化银晶体群: 3 个亚群, ECD 对数正态; a = (λ_k a0^β / (φ η H_s))^(1/(1+β)),  H_s = 0.8/EI
    每亚群涂布量 (彩色: 染料当量; 黑白: g Ag/m²) 由该片自己的特性曲线非负最小二乘定
                         │
 ② 曝光 H (lux·s) → 每晶体有效光子数 ~ Poisson(φ·a·(a/a0)^β·H); ≥ r 个 → 可显影 (P = gammainc(r, λ)); 灰雾 1 − e^(−a/a_f)
                         │                               显影液 (黑白, T50): r 与显影晶体成团 (Thomas 过程 μ, σ)
                         ▼
 ③ 显影 ─┬─ 黑白 (显式银粒, T47): 每颗显影晶体原位长成银丝团 (银质量守恒: 丝长 = 银体积 / 丝截面; 丝径 0.04 µm,
         │    丝团面积 = 4 × 晶体), 投影为不透明细丝的并集; 透射率 exp(−Σ τ); 漫射收集 = 宏观 Callier (T55g):
         │    丝团不透明 (镜面统计), 漫射密度 = 镜面 / Q (Q 1.4; 起伏与平均同一比例) —— T47 / filmlab 为每颗 g = 1/Q
         └─ 彩色 (染料云, T46): 每颗显影晶体生成一团染料云 (积分密度 κ·v, 产量伽马随机 CV 0.3,
              云的高斯 σ = √((ECD/4)² + L²), L 由冲洗工艺定)
                         │
 ④ 像素 (边长 px = 画幅长边 / 图像长边): 透射率在像素面积上积分, D_px = −log10 ⟨T⟩_px
    闭式解: 平均 E[T] = exp(−Σ n p g A) (泊松布尔模型), 透射率协方差 Cov_T(r) (含成团的交叉项) → 任意孔径的 RMS 颗粒度
                         │
 ⑤ 颗粒粗细 k (T53): 所有颗粒线尺度 ×k, 投影光学截面守恒 → 特性曲线不变, 颗粒场 = k = 1 的场放大 k 倍
```

不在输出端加任何统计噪声。颗粒的位置、数目与强度只来自晶体。

## 2. 安装与运行

```bash
pip install -e silvergrain[image,test]     # 或直接把仓库根目录放进 PYTHONPATH (扁平布局: 本目录就是包)
python -m pytest silvergrain/tests -m "not slow"     # 约 1 分钟 (另有 1 项 slow: T46 全网格留一)
python -m silvergrain.validation                     # 独立检验, 结果写入 silvergrain/validation/results/report.json
python -m silvergrain.examples.apply_grain synthetic out.jpg --film kodak_trix_400 --developer rodinal --phone out_phone.jpg
```

### 2.1 给自己的照片加颗粒（命令行，T55k；手机 / 相机照片的读写 T55l）

```bash
python -m silvergrain IMG_1234.HEIC IMG_1234_trix.jpg                           # 默认: Tri-X 400 / D-76, 只加颗粒
python -m silvergrain 照片.jpg 照片_rodinal.jpg --film kodak_trix_400 --developer rodinal
python -m silvergrain 照片.jpg 照片_portra.jpg --film kodak_portra_400            # 彩色负片的颗粒
python -m silvergrain 照片.jpg 照片_portra_full.jpg --film kodak_portra_400 --mode full   # 整卷胶片: 该片的影调与颜色
python -m silvergrain IMG_0001.dng 黑白.tif --film kodak_trix_400 --mode full --filter 25 --bits 16
python -m silvergrain --list                                                    # 可用的胶片、显影液、画幅
```

- **输入**（直接用手机或相机导出的文件，不用先转换）：
  - JPEG / PNG / TIFF / WebP，8 位或 16 位；灰度、灰度 + 透明、RGBA、调色板图都可以。
  - HEIC / HEIF（iPhone 默认格式；10 位也可以）：需要 `pip install pillow-heif`，没装时会提示。
  - DNG 与相机 RAW（.dng .cr2 .cr3 .nef .arw .raf …）：需要 `pip install rawpy`。RAW 按线性 ProPhoto 解出（相机白平衡，不自动提亮，不截掉 sRGB 之外的颜色），再乘一个常数使亮度的第 99 百分位 = 0.85（`--raw-p99`）。
  - 16 位 PNG 需要 `pip install imagecodecs`（Pillow 只能读成 8 位，没装时会提示）；TIFF 用 tifffile。
- **方向**：手机照片的 EXIF 方向会先转正，输出是正的，方向标记写成 1。
- **颜色**：
  - 照片里嵌入的色彩配置（ICC）会被读出：iPhone / 安卓的 Display P3、相机的 Adobe RGB、ProPhoto 等都按它们自己的颜色解码。没有 ICC 时看 EXIF（Adobe RGB 的 "R03" 标记）与 HEIC 的 nclx；都没有就按 sRGB。
  - 胶片收到的是照片真实的颜色（包括 sRGB 装不下的鲜艳红、绿），不会先被截到 sRGB。
  - `grain` 模式输出写回输入的色彩空间，并嵌入同一份 ICC：除了颗粒，看起来和原图一样。RAW 输出 Display P3。
  - `full` 模式输出 sRGB（输入带 ICC 时嵌入 sRGB 配置）：输出的影调与颜色是冲印店扫描出来的 sRGB 码值，没有 sRGB 之外的颜色。
  - CMYK 的 JPEG / TIFF 需要嵌入 ICC（经 littlecms 转成 sRGB），没有 ICC 时报错。
- **输出**：
  - `.jpg` / `.webp` 为 8 位；`.png` / `.tif` 可以 8 位或 16 位（`--bits 16`）。尺寸与输入相同（`--output-px` 可缩小）。
  - EXIF（相机、镜头、曝光、时间、GPS …）原样保留，但去掉缩略图、方向写成 1；图像说明（ImageDescription）里记下 silvergrain 的参数，例如 `silvergrain 0.1.0: film=kodak_trix_400 developer=d76 grain_scale=1.0 … seed=0`。
  - 透明度在 PNG / TIFF / WebP 里保留；JPEG 没有透明度。
  - 命令行结束时会打印读入的色彩空间与位深，以及做过的转换（例如 "CMYK 经 littlecms 转为 sRGB"）。
- **常用参数**：
  - `--film`、`--developer`（黑白片；默认 D-76）；
  - `--grain-scale` 颗粒粗细 k（0.5–3）；
  - `--format` 画幅（默认 35mm；"645"、"6x7" 或长边毫米数，画幅越大颗粒越细）；
  - `--mode grain|full`；
  - `--filter` Wratten 滤镜号（只影响底片曝光，黑白常用 8 / 15 / 25）；
  - `--ev` 曝光补偿；
  - `--seed` 随机种子（同一种子结果完全相同）；
  - `--timing` full 模式的冲印店定光（默认 auto：校正曝光、保持颜色）。
- **怎么选**：
  - `grain`（默认）保留照片本身的影调与颜色，只加这卷胶片、这家冲印店扫描出来会有的颗粒；
  - `full` 把照片当作景物，重新拍在这卷胶片上并由冲印店印出（黑白片得到黑白照片，Portra 有自己的影调与颜色）。
  - 想要颗粒更明显：用更小的画幅（`--format half`）、Rodinal、或 `--grain-scale 1.5–2`。不要指望在手机尺寸看到 35 mm 的颗粒：缩小会平均掉颗粒。
- **速度与内存**（4 核；`--workers` 默认按 CPU 数与可用内存自动选，结果与并行数无关）：见第 7 节。5000 万像素的手机 / 相机照片也能跑（T55l 实测见 docs）。
- 同样的事在 Python 里：

```python
import silvergrain as sg
r = sg.apply_to_image("IMG_1234.HEIC", "kodak_portra_400", mode="grain", seed=1)   # 也可以传线性浮点数组 (线性 sRGB)
r.save("IMG_1234_portra.jpg")         # 写回照片的色彩空间、ICC 与 EXIF; r.linear 是线性 sRGB 原色的浮点 (广色域的颜色可 < 0 或 > 1)
ph = sg.read_photo("IMG_1234.HEIC")   # 只读文件: ph.linear, ph.space ("display_p3" …), ph.icc, ph.exif, ph.alpha
```

## 3. API

```python
import silvergrain as sg

sg.films(), sg.developers()                       # 数据库: {键: Film}, {键: Developer}
em = sg.derive("kodak_trix_400", "rodinal", grain_scale=1.0)   # Film + Developer + k → Emulsion (晶体群)
em.spec                                            # silver.SilverSpec (黑白) / dye.GrainSpec (彩色), 全部物理量
em.mean_density(H)                                 # 闭式平均密度 (不含片基)

r = sg.render(em, exposure=H, px_um=6.0, seed=1)   # 或 density=…, format="35mm"
r.density, r.mean, r.fluctuation, r.method        # 逐像素颗粒密度、闭式平均、两者之差、渲染法

sg.granularity(em, density=1.0, aperture_um=48)    # 闭式 RMS 颗粒度 (净密度 1.0, 48 µm 圆孔; 彩色返回每层)

out = sg.apply_to_image(image, film="kodak_trix_400", developer=None, grain_scale=1.0, format="35mm",
                        output_px=None, mode="grain", exposure_ev=0.0, metering="fixed",
                        filter=None, scanner=None, seed=0, method="auto")
out.linear, out.encoded, out.info, out.save("x.jpg")
```

- `Film`：`key`、`name`、`kind`（bw / negative / reversal）、`ei`、`thickness_um`（None 表示三维晶体）、`crystal`、`illuminant`、`process`、`official`（官方颗粒度、测量条件、来源 URL），以及方法 `curve()`、`spectral()`。
- `Developer`：`d76`、`xtol`、`rodinal`、`fx39`（T50），以及彩色的 `C-41`、`ECN-2`、`E-6`（T46）。属性有 `cluster_mu`、`cluster_um`，`photons_r(film)` 给出该片在这种显影液下的阈值。
- 底层的物理模块是 `silvergrain.silver`（显式银粒）、`silvergrain.dye`（染料云 / κ 银量）和 `silvergrain.constants`。函数名与原来的 `filmlab.grain` 相同。

### 3.1 render 的两种黑白渲染法

| method | 做法 | 用于 |
|---|---|---|
| `explicit` | 每颗晶体在连续坐标中撒下（泊松 / 成团），显影后按银丝团形状沉积，在透射率域积分到像素。与 filmlab 整帧用的是同一个渲染器。 | 小图、细像素、需要真实颗粒形状时。约 1–3 分钟 / 百万像素（6 µm 像素） |
| `closed_form` | 用闭式透射率协方差（含成团）在像素方盒上积分，得到像素间协方差。像素透射率取对数正态 `T = E[T]·exp(s z − s²/2)`，均值、方差、像素间协方差都与闭式解严格相等。按 log H 每 0.1 一档插值。 | 大图。`auto`：等效像素 px/k ≥ 2.85 µm（宏观 Callier，T55j；原 3 µm）时使用 |

两者的比较见 `validation/fastpath.py`，这里只列结论：像素 σ_D 之比在 k = 1 时为 0.95–1.08，k = 2、6 µm 时为 0.92–0.94；平均密度之差 ≤ 0.008 D（Rodinal 成团时最大）。

彩色的染料云路径本身就是计数级的显式模拟，不需要近似。为限制内存，按 256 行分条渲染。

## 4. apply_to_image 的物理定义

0. **读入**：可以是 sRGB 编码的 8 / 16 位 JPEG、PNG、TIFF，也可以是线性浮点数组；彩色或单色均可，尺寸和长宽比不限。整数输入按 sRGB 解码，浮点输入默认当作线性。
1. **几何**：画幅长边对图像长边，`px_um = 画幅长边 × 1000 / 图像长边像素数`。画幅默认 35 mm，可选 half、110、645、6x7、4x5…，也可以直接给长边的 mm 数。给了 `output_px` 时，先在线性光里按面积平均缩小，相当于以输出像素为扫描孔径。
2. **曝光**：
   - 照片的线性值当作景物反射率，中灰取 0.18。
   - 用 RGB → 光谱上采样得到反射光谱（Jakob–Hanika 2019 查找表，与 filmlab 同一方法），在胶片的设计光源下照明（日光片 D55，灯光片 3200 K）。
   - 可选镜头前加 Wratten 滤镜（T49 实测透过率），默认按中性灰补偿滤镜系数。
   - 按胶片每层自己的光谱感光度积分：黑白片用 T48 / T49b 的逐片全色光谱，彩色片用三层光谱。
   - 测光按 ISO 约定，18% 灰落在 `H = 10/EI`；`exposure_ev` 再乘 2^EV。`metering="average"` 时以对数平均亮度当中灰。
3. **底片**：晶体模型给出平均密度（闭式特性曲线）和逐像素的颗粒密度（`render`）。
4. **输出**，分两种模式。两种模式都经**冲印店的实测影调**（T55b，`lab="rpl_noritsu"`，默认），即输出码值 ↔ 底片密度：
   - **数据**：`data/lab_tone.json`。RPL Noritsu 的扫描与同一底片灯箱翻拍配准后，在底片密度上分档取码值。
     - 黑白：T51b 的 14 帧（Tri-X、HP5+）；
     - 彩色：T54 的 31 帧（5 种彩负），每通道一条，按 u_c 换到模型染料密度。
   - 冲印店逐帧定光只平移密度轴，所以曲线写成 `code = T(D − D_118)`。帧间合并在码值域做：各帧三次拟合的局部斜率取中位，再积分。黑白中灰处斜率 299 码值/D（帧间四分位 272–328），对应 T51b 记录的 302。
   - 这是冲印店的属性（同 filmlab T44 的黑位），只存测量，不是对颗粒的拟合。
   - EPFL Frontier 的配准是对景物曝光（数码 RAW）的，不是对底片密度，含 800T 自己的曲线，所以没有 Frontier 影调。
   - `lab=None` 为 T55 的旧做法（场景线性 + 直线反转），只为对照。
   - **`mode="full"`（整卷胶片）**：光谱曝光 → 该片的特性曲线与颗粒 → 底片密度 → 冲印店定光与影调 → 码值。
     - `timing="auto"`（默认）：冲印店在**无颗粒密度**上自动定光（同 filmlab T47 的预扫），只校正曝光、保持中性平衡（T55j）。黑白：整帧平均密度 → 码值 118。彩色：该片中性灰在曝光 H* 下的三层密度印成 118，H* 使其 BT.601 加权密度等于整帧平均的同一加权，颜色不随画面内容变。
       - 依据：RPL 32 帧彩负扫描的整帧平均颜色保留（ln R/G 中位 +0.26、ln B/G −0.26），中性墙接近中性（+0.04 / −0.09）；灰世界分数 a = −0.07 ± 0.05（R/G）、−0.17 ± 0.06（B/G），即 a ≈ 0（`t55j`）。
     - `timing="greyworld"`：每通道把整帧平均印成中灰（T55b–T55i 的 "auto"，只为对照）。暖色帧被推冷、蓝色帧被推暖（view8 的藏青背景、桃色云）。
     - `timing="fixed"`：测光中灰的密度 → 码值 118，此时曝光补偿可见。
     - 反转片：正片透射率 `10^−(D − D_min)`。
   - **`mode="grain"`（只加颗粒，默认；T55d 的底片，T55j 的传递）**：输出仍是这张照片（影调、颜色），只加物理颗粒。
     - **底片与 full 模式是同一张**：
       - 该片自己的光谱曝光（RGB → 光谱 → 该片光谱感光度，可选 Wratten 滤镜；18% 灰 = 10/EI × 2^EV）经特性曲线得到平均密度 D̄ 与逐像素颗粒密度，`δ = D_px − D̄`。
       - 照片的码值不参与密度。蓝色背景按全色片对蓝光的实际曝光决定颗粒；加滤镜会改变底片各处的密度与颗粒，照片影调不变。
     - **颗粒强度（T55j）**：起伏 δ 属于底片；印片的传递属于这一点在相纸上的位置，而 grain 模式里这就是照片显示出来的影调。
       - `u_p = T⁻¹(照片码值)`（彩色每通道，黑白用 BT.709 亮度），这一点印成 `T(u_p)`，颗粒让它变为 `T(u_p + δ)`。
       - 相对亮度因子 `f = lin(T(u_p + δ)) / lin(T(u_p))`。二阶平均偏移按同一 u 的系综扣除，只剩物理的 −log⟨T⟩。
       - T55d 在该片自己印出的位置 `D̄ − m` 传递。该片把一点印得比照片暗得多时（Tri-X 上的深红、Portra 的 G/B 层在红花上），f 在 0 与数倍之间摆动，乘到中间调上就是胡椒点：码值 15–30 有 3.8–10% 的像素变纯黑。T55j 为 0–0.03%（k = 1）。
       - 该片印出的影调与照片相同时两者逐点相同（相关 0.9999，σ 相同）；`grain_density="film_print"` 保留 T55d 的做法，只为对照。
     - **输出 = 照片 × f**：
       - **黑白**：中性因子，三通道同一个 f。某个通道会超过正像的白时，保持亮度 Y' 与色相，只把色度向白收（同相纸接近纸白时颜色变淡），不截断亮的颗粒（T55c）。冲印店 USM 作用于亮度的变化。
       - **彩色负片**：每层自己的 f_c（该层的曝光来自该层的光谱感光度）乘到对应通道。
       - **反转片**：`f = 10^−δ`。
       - 照片按显示的样子处理（HDR 截到 1），全黑像素保持黑。
     - **与 full 模式一致**：full 模式在同一点输出 `lin(T(D̄ − m + δ))`，它对无颗粒值的相对起伏就是 f。所以两种模式在同一像素的相对亮度起伏相同：
       - 不加冲印店扫描时严格相等（测试 `test_grain_mode_equals_full_mode_fluctuation`）；
       - 加 Noritsu 时，锐化的作用域不同（grain 模式作用于亮度变化，full 模式作用于整幅码值）：黑白 1.000，彩色每通道 0.92–1.03（T55e；0.92 是蓝块的 R 通道）。
       - 区别只在底下的图：full 是这张底片的印片，grain 是照片本身。
     - `grain_density="photo"` 为 T55b/c 的旧做法（由照片亮度的码值经冲印店影调反推密度），只为对照。
5. **冲印店扫描**（`scanner="auto"`，默认）：与 `lab` 同一家冲印店，rpl_noritsu → Noritsu HS-1800 的采样链（T55e）；`scanner=None` 关闭。
   - **线阵 CCD 在原生间距上采样**：原生间距 = 横跨片带的画面尺寸 / CCD 线数——135 为 24 mm / 4492 = 5.34 µm，120 为 56 mm / 4824 = 11.6 µm（HS-1800 的最大分辨率）。底片就渲染在原生网格上，像素孔径 = 原生像素（填充 1）；扫描光学 σ 拟合为 0。
   - **按这张照片的像素数订扫描**：冲印店软件把原生扫描缩小到照片的尺寸，核为按倍数拉宽的三角核（带抗混叠的双线性）。RPL 645 文件就是原生 4824 × 3533 缩小 1.7253 倍；真实扫描每列 / 每行的颗粒方差以 0.2747 周/像素调制，只有这种核给出这个深度。照片比原生网格细时，原生扫描再线性放大（扫描仪分辨不了更细的东西）。
   - **锐化**：输出像素上的可分离 3 抽头核 `[−k, 1 + 2k, −k]`，输送方向 kx 0.157、CCD 方向 ky 0.306（彩色训练帧的 2D 颗粒谱拟合；直边与 T51 一致）。CCD 方向取照片里物理长度最接近横跨片带尺寸的那一边。
   - **色度平滑**（T55i，彩色）：编码后的 BT.601 Cb / Cr 上的高斯，σ 1.75 输出像素，亮度逐点不变。RPL 彩色扫描的颗粒几乎无色（48 µm 通道相关 0.80–0.94，σ_R / σ_Y 1.01–1.09；独立染料层应为约 1.5），只锐化亮度、不处理色度时模型的颗粒是 RGB 各自独立的彩色噪声。σ 在训练片（Pro 400H、Portra 400 / 160）的色度 / 亮度功率谱比上拟合（模型输出先经 8 位与真实文件同一量化表的 JPEG 4:2:0），留出 Portra 800 / Ektar 100 通过（log 功率比 RMS 2.1 / 1.9 → 0.6）。交付文件的 4:2:0 是格式，不在库里做（RPL 彩色扫描的文件头都是 4:2:0，只解释 > 0.25 周/像素的部分）。
   - Frontier 的参数仍是 T51 的（Frontier 没有原生采样模型，用 T51 的高斯光学 + 方盒 + USM + 色度降噪）。
   - grain 模式下，采样链作用于底片（颗粒），锐化作用于亮度的变化。
6. **输出**：线性 sRGB 与 sRGB 编码。不加噪声，不调色。

## 5. 胶片与显影液

| 胶片 | 键 | 类 | EI | 晶体 | 曲线 | 官方颗粒度 |
|---|---|---|---|---|---|---|
| Kodak Tri-X 400 | `kodak_trix_400` | 黑白 | 400 | 三维 | Schmidt D-76 原液 20 °C 9 min（T47） | RMS 17（HC-110） |
| Kodak T-Max 100 | `kodak_tmax_100` | 黑白 | 100 | T-GRAIN 0.12 µm | Kodak D-76 7.5 min | RMS 8（D-76） |
| Kodak T-Max 400 | `kodak_tmax_400` | 黑白 | 400 | T-GRAIN | Kodak D-76 8 min | RMS 10（D-76） |
| Kodak Plus-X 125 | `kodak_plusx_125` | 黑白 | 125 | 三维 | 借 HC-110 曲线 | RMS 10（HC-110） |
| Ilford HP5 Plus | `ilford_hp5_plus` | 黑白 | 400 | 三维 | 借 ILFOTEC HC 曲线 | 不公布 |
| Ilford FP4 Plus | `ilford_fp4_plus` | 黑白 | 125 | 三维 | 借 ILFOTEC HC 曲线 | 不公布 |
| Ilford Delta 100 / 400 | `ilford_delta_100` / `_400` | 黑白 | 100 / 400 | 平板（按 T 颗粒，假设） | ID-11 | 不公布 |
| Ilford Pan F Plus | `ilford_pan_f_plus` | 黑白 | 50 | 三维 | Schmidt D-76 | 不公布 |
| Fujifilm Acros 100 | `fuji_acros_100` | 黑白 | 100 | Σ（按 T 颗粒，假设） | Fuji D-76 7 min | RMS 7（Microfine） |
| Kodak Vision3 500T / 200T / 250D / 50D | `kodak_vision3_*` | 电影负片 | 500 / 200 / 250 / 50 | T 颗粒 | 数据册（ECN-2） | 每层 RMS 曲线（数字化） |
| Kodak Portra 160 / 400 / 800 | `kodak_portra_*` | 负片 | | T 颗粒 | 数据册（C-41） | PGI 28 / 37 / 48 |
| Kodak Ektar 100、Gold 200、UltraMax 400 | | 负片 | | T 颗粒 | 数据册 | PGI <25 / 44 / 46 |
| Fujifilm Pro 400H、Superia X-TRA 400、C200 | | 负片 | | 按平板（假设） | 数据册 | Fuji RMS 4 / 4 / 4 |
| Fujifilm Provia 100F、Velvia 100、Kodak Ektachrome 100 | | 反转 | 100 | 按 T 颗粒（假设） | 数据册（E-6） | RMS 8 / 8 / 8 |
| Kodak Kodachrome 64 | `kodak_kodachrome_64` | 反转 | 64 | 三维 | 数据册 | RMS 10。K-14 冲洗没有建模，这里按 E-6，没有进入检验 |

- 显影液（黑白，T50；μ 为每团平均显影晶体数）：
  - D-76：参照，泊松；
  - XTOL：不成团，r 按片；
  - Rodinal：μ 2、σ 1 µm；
  - FX-39：μ 0.5、σ 1.5 µm。
- 冲洗工艺（彩色，T46）：C-41 / ECN-2（产量 CV 0.3，L 1 µm）、E-6（κ ×5.41）。

数据文件都在 `data/`，每一条都有来源；`database.py` 列出了全部文件：
- `bw_t48.json`、`bw_t49_spectra.json`、`bw_t50_developers.json`、`wratten_filters.json`：从 filmlab/data 移来。
- `universal.json`：通用常数。
- `colour_films.json`：彩色片的曲线与光谱，由 filmlab 档案导出（spektrafilm，CC BY-SA 4.0）。
- `official_rms.tsv`：46 种胶片的官方颗粒度与测量条件，即 T46 的 films.tsv。
- `kodak_gran/`：Kodak 电影负片的颗粒度曲线数字化。
- `scanners.json`：冲印店的扫描参数（Noritsu 为 T55e 的线阵 CCD 采样链，Frontier 为 T51）。

## 6. 检验（`python -m silvergrain.validation`；只用颗粒数据，不用任何 800T 管线）

| 检验 | silvergrain 的结果 | 与原文档 |
|---|---|---|
| T46：38 种胶片官方 RMS 留一 | β 0.875、η 0.0248；留一 \|log\| 中位 0.170（×1.19）、RMS 0.208；电影负片 0.89–0.97 | 逐片比值与 `tools/eval/t46/loo.json` **逐位相同** |
| T47：Schmidt Tri-X / D-76 四孔径 | 模型 / 实测 −1：+0.4%、+0.2%、−2.2%、+2.2%（门槛 ±15%）；19 级密度最大 \|ΔD\| 0.089；Kodak 48 µm 14.6（官方 17，HC-110） | 逐位相同 |
| T47b：官方 RMS | T-Max 100 1.00、T-Max 400 1.11（D-76，判定）；Tri-X 0.86、Plus-X 1.06、Acros 1.14（只报告） | 逐位相同 |
| T47b：Schmidt 6 种片 | Tri-X 1.04（标定）；T-Max 100 1.14、T-Max 400 0.90、Delta 100 0.91、Delta 400 1.00、Pan F+ 0.70；留出 \|log\| 中位 0.10、RMS 0.18 | 逐位相同 |
| T50：D-76 参照 RMS_D | Tri-X 13.6 / 13.0、T-Max 100 9.0 / 7.9、T-Max 400 11.6 / 12.9、Delta 100 7.9 / 8.7、Delta 400 9.9 / 9.9、Pan F+ 6.2 / 8.8 | 与 T50 表 4.1 相同 |
| T50：显影液（数据库参数） | XTOL：RMS 倍数 ±20% 内 5/6、a_k 6/6。Rodinal（μ 2、σ 1）：Tri-X 1.42 / 1.58、Delta 100 1.50 / 1.57。T-Max 100 偏粗、Delta 400 偏细 | 与 T50 表 4.2 一致（全网格留一：`--full-t50`） |
| T53：颗粒粗细 k | σ√A(48 µm) ÷ k = 0.98–1.00；曲线最大差 0.006 D；涂布银 ∝ k（三维） | 与 `tools/eval/t53/validate.json` 逐位相同 |
| 快速路径 | closed_form / explicit 的像素 σ（k = 1）：4 µm 0.86–1.00、6 µm 0.92–1.03、12 µm 0.97–1.24（T55g：显式在粗像素上把不透明重叠抹平，≥ 3 µm 默认 closed_form） | 新 |
| T55i：彩负每层 σ(D) 对 Kodak 5219 / 5213 / 5207 / 5203 | 趾部（净 D ≤ 0.2）R / G 0.87–1.06、B 0.65–0.71；D ≥ 1 模型下降得比 Kodak 少：R / G 1.18–1.56、B 0.84–0.90（与黑白 T55g 前的偏平方向相反，见局限 9） | 新 |
| T55i：Noritsu 色度 | RPL 彩色扫描为 JPEG 4:2:0；颗粒色度 / 亮度功率比（0.06–0.31 周/像素）log RMS：只锐化亮度 1.89（训练）/ 2.03（留出），加色度平滑 σ 1.75 后 0.61 / 0.61 | 新；亮度不变 |
| T55h：Ilford 三维片 | Ilford 电影负片 RMS（D-96）：HP5 Plus 16、FP4 Plus 10；模型 14.6 / 9.8。HP5+ 的 σ–D 形状没有独立数据；RPL 留出不通过（见局限 8） | 新 |
| T55g：σ 对密度的形状（独立数据） | Tri-X 5233（SMPTE 1968）σ ∝ D^p：数据 p 0.40–0.44，模型 0.35（T47 方式 0.23）；Plus-X 4231 0.25–0.29 / 0.27；ISPRS 2405 σ(1.4)/σ(0.7) 中位 1.29，模型 1.27。η 在新方式下按 T47 的 Schmidt 标定重标 6.608 → 9.335，四孔径 +0.4 / +0.2 / −2.1 / +2.3%，Kodak 48 µm 15.25 | 新；T47 / T47b / T50 / T53 的逐位检验仍在 T47 方式下 |
| 真实扫描（记录值） | 见下 | 新 |

**真实扫描的检验**（`validation/realscan.py`；只用记录的测量，不下载）。条件与 RPL 645 Noritsu（约 20 µm/像素）相同：均匀 18% 灰 × 2^EV，Tri-X 用 XTOL，HP5+ 用 D-76。

| | Tri-X（XTOL） | HP5+（D-76） |
|---|---|---|
| 胶片侧：(真实 σ_48 / 真实斜率) ÷ (silvergrain σ_48 / silvergrain 斜率)，码值 68–184（Noritsu 采样链，T55e） | 1.03–1.18（full）、0.94–1.11（grain） | 1.32–1.56（full）、1.29–1.39（grain） |
| filmlab 模型的同一量（T51b） | 0.98–1.12 | 1.28–1.42（HP5+ 偏细是已知弱项） |
| 影调斜率 dCode/dD（码值 68 / 99 / 138 / 184） | RPL 275 / 302 / 302 / 242；silvergrain full 124 / 171 / 230 / 300 | RPL 249 / 267 / 261 / 197；full 122 / 171 / 225 / 297 |
| 谱形 P(f)/P(0.11)，f = 0.30 / 0.48 周/像素 | 真实 1.15 / 1.42；不经扫描 0.95 / 0.97（白）；经 Noritsu 采样链 1.42 / 1.40（T55c 的链 1.32 / 0.99） | 真实 0.89 / 0.99；不经扫描 1.00 / 1.04；经 Noritsu 1.30 / 1.31 |

- 这一节用 lab=None 的旧影调（直线反转），所以同码值比值由影调主导；同码值的物理口径见下一张表（冲印店实测影调）。
- **胶片物理与 filmlab 一致**：T55e 的采样链下 Tri-X 胶片侧 1.03–1.18，filmlab 0.98–1.12。
- **谱形**：不经扫描时 20 µm 像素上是白噪声。经 Noritsu 采样链后，顶部倍频程与真实 Tri-X 相同；中频（0.3 周/像素）高 1.2–1.5 倍，这是 3 抽头核的形状。
- **2D 谱、行列方差调制、邻点相关**的检验见 `scanner_fit`（T55e，第 4 节第 5 步与 docs/tasks/T55 T55e 节）：彩色训练帧拟合锐化，彩色留出与黑白跨片种的谱形 RMS 与训练相同（0.195 / 0.198 / 0.197；不锐化 0.64–0.66，T55c 的链 0.65）。

**冲印店实测影调下的同码值检验**（`validation/realscan.py: lab_compare`）。条件为 RPL 645、20 µm/像素（`film_gauge="120"`），默认冲印店：影调 rpl_noritsu，Noritsu HS-1800 采样链（T55e）。σ_48 为真实 / silvergrain，括号内为 T55d（T55c 的高斯光学 + USM）：

| 片 | 码值 68 | 99 | 138 | 184 | 手机 σ_px | filmlab（T51b） |
|---|---|---|---|---|---|---|
| Tri-X（XTOL），full（固定定光） | 1.13（1.42） | 1.11（1.40） | 1.12（1.42） | 1.01（1.29） | 1.06（148）/ 1.03（184） | 1.03 / 1.00 / 1.01 / 0.90 |
| Tri-X，grain（固定定光） | 1.06（1.32） | 1.06（1.35） | 1.19（1.51） | 1.20（1.52） | 1.16 / 1.22 | |
| HP5+（D-76），full | 1.20（1.49） | 1.28（1.60） | 1.24（1.56） | 1.19（1.50） | 1.04 / 1.19 / 1.12 | 1.04 / 1.12 / 1.09 / 1.06 |
| HP5+，grain | 1.13（1.40） | 1.25（1.56） | 1.31（1.65） | 1.42（1.79） | 1.01 / 1.29 / 1.35 | |

- **T55d 起 grain 模式与 full 模式同一底片、同一相对起伏**：在均匀灰块上，grain 模式的比值是"照片码值"（场景线性的 sRGB）处的读数，而底片印片的码值与之不同，所以与 full 模式的同码值表不同；同码值比较的物理口径是 full 模式。
- **T55 的影调差距已消失**：T55 里同码值弱 1.5–2.9 倍，来自"场景线性"影调；改用冲印店实测影调后，这一部分不再存在。
- **T55c 剩下的 1.3–1.4 倍已归因（T55e）**：来自扫描链。T55c 在输出像素上加高斯模糊（σ 0.45 像素）再做径向 USM；真实 HS-1800 在原生 11.6 µm 上采样，缩小时混叠，没有可测的光学模糊，锐化是可分离的 3 抽头核。改正后 Tri-X 为 1.0–1.2，HP5+ 的 1.2–1.3 是已知的胶片侧偏细。
- **颗粒随底片密度增长**：T55f 用底片翻拍配准定位到胶片侧 σ_D(D)。T55g 用独立数据（SMPTE 1968、ISPRS）定了漫射收集的作用方式（宏观 Callier）：Tri-X 的 RPL 留出通过（真实 / 模型 0.95–1.09），HP5+ 仍偏（局限 8）。
- **彩色**（RPL 5 种彩负，grain）：亮部（码值 ≥ 170）0.92–1.43，暗部 1.3–2.6；暗部与 T54 一致，未归因。T55i 的亮度胶片侧（每帧实测影调，模型三层独立颗粒）：暗（码值 50–130）1.21–2.14，亮（150–220）0.90–1.20；比值跟输出码值走（log 比每 100 码值 −0.57…−0.96），不跟底片密度走（−0.05…+0.78）。排除的：胶片趾部（Kodak 每层在 D ≤ 0.2 的 R / G 为 0.87–1.06）、影调斜率估计法（非参数斜率下码值系数 −0.46…−1.05）、冲印店的局部反差（景物结构 120–750 µm 的局部传递在暗部与亮部相同到 ±20%）、景物纹理（相邻包围帧平坦块相关 0.04–0.08，黑白同样 0.06–0.07 而黑白没有这一差距）。剩下 < 120 µm 的冲印店处理，现有数据（一个场景、每张底片一次扫描）分不开（局限 9）。
- **分布形状**（T55c，`validation/results/distribution_shape.json`，真实为 `validation/data/realscan_shape_reference.json`）：
  - 三种模型（silvergrain grain / full、filmlab）在均匀块上都接近正态，且符号与真实相同：暗部偏度为正（亮的尾巴），亮部为负。
  - 真实的尾巴更重：暗部偏度 +0.43、超额峰度 +0.67、|z| > 3 为 0.57%；模型为 +0.15–0.26、≈ 0、0.28–0.37%。
  - 没有模型在暗部出现黑点：z < −3 的比例 ≤ 0.05%，与真实相同。

## 7. 性能（T55k：4 核机器，`workers="auto"`；结果与并行数无关，与单进程逐位相同）

花（FiveK a3759）3040 × 2014，35 mm，扫描仪原生网格 2600 万像素；以及同一张放大到 6000 × 3975（24 MP）。峰值内存含调用者自己持有的 float64 输入（24 MP 时 0.58 GB）：

| 胶片 / 显影液 | 模式 | 渲染法 | 6 MP：T55j → T55k | 24 MP：T55j → T55k |
|---|---|---|---|---|
| Tri-X / D-76，k = 1 | grain | closed_form | 128 s / 3.1 GB → **25 s / 1.6 GB** | 164 s / 4.7 GB → **43 s / 3.4 GB** |
| Tri-X / Rodinal，k = 1 | grain | closed_form（含成团协方差） | 201 s / 3.1 GB → **39 s / 1.5 GB** | 273 s / 4.7 GB → **55 s / 3.3 GB** |
| Tri-X / D-76，k = 2 | grain | closed_form | 132 s / 3.1 GB → **26 s / 1.7 GB** | 174 s / 4.8 GB → **43 s / 3.4 GB** |
| Portra 400 / C-41 | grain | 染料云（计数级） | 336 s / 2.8 GB → **97 s / 3.2 GB** | 373 s / 7.7 GB → **131 s / 4.3 GB** |
| Portra 400 / C-41 | full | 染料云 | 328 s / 2.8 GB → **93 s / 3.1 GB** | 352 s / 6.8 GB → **115 s / 4.1 GB** |
| Tri-X / D-76，强制 explicit | — | 显式银粒（多进程） | 输出 600 px（原生 2400 × 1590）：102 s → **28 s** | 单进程约 84 s / 百万像素，4 进程约快 2.7–3.6 倍 |

- 原生网格的上限是 2600 万像素，所以 6 MP 与 24 MP 的渲染量相同。24 MP 多出的时间与内存都在照片网格上的曝光与冲印店步骤。
- Portra 在 6 MP 时内存比单进程多约 0.4 GB：4 个条带同时在算，每个约 0.4 GB。`workers="auto"` 按可用内存的一半封顶，内存少的机器会自动减少并行数。
- 测量：`scratchpad/t55k/w/memprof.py`、`bench.sh`；逐位比较：`refout.py`、`cmp.py`（docs/tasks/T55 的 T55k 节）。

## 8. 局限

以下来自 T45–T54 的负责人结论，T55 没有改变。

1. **没有 3200 片**：T-Max P3200、Delta 3200 都没有档案。P3200 的曝光指数不明；Ilford 不公布 RMS。
2. **推冲不可用（T50 结论 3）**：只降低显影阈值，模型方向是错的——颗粒不变、反差不增、灰雾不增。推冲需要显影动力学，所以 `bw_t50_developers.json` 的 push 只作记录，`developers()` 里不列。
3. **HP5+ / FP4 的楔常数（T49b）**：Ilford 光谱图共用一个楔常数 k = 3.01，HP5 与 FP4 不能同时吻合。Delta、Pan F 的光谱是预测，HP5 的红端不可靠。
   - HP5+ 的晶体群由通用常数推出，胶片侧颗粒偏细约 1.35 倍（T51b）。
4. **Pan F+ 偏细**：预测 / 实测 0.70，按实情记录，没有调参。
5. **XTOL 的顺序（T50）**：真实 XTOL 比 D-76 细约 10%，模型给不出来，因为成团只会让颗粒变粗。
6. **FX39**：T47 的留出检验没通过；T50 的成团模型对 T-Max 100 偏粗、Delta 400 偏细。显影液对银丝形态的影响缺少独立数据。显式银粒只适用于 D-76 一类的溶解性显影。
7. **三维晶体的 β 弱**：T46 的 η、β 对 T 颗粒较好，三维晶体（Tri-X、Plus-X、HP5+）的尺寸关系不理想。T47 的 ×6.61 效率修正只由 Schmidt Tri-X 标定。
   - 其他已知偏差：较老或消费级彩负（Gold 200、Superia 100 / Reala、RTP II）偏细约 1.35 倍；Portra 800 偏细。
   - 染料产量 CV 0.3 是量级估计。
8. **冲印店扫描**（T55e）：
   - Noritsu 的锐化 (kx, ky) 是在 RPL 645（缩小 1.7253 倍）上测的，按输出像素用于其他倍数是假设；135 的原生间距来自规格表，没有 RPL 的 135 扫描可验证。
   - **胶片侧 σ_D 对密度的形状**（T55f 定位，T55g 修正）：漫射收集改为宏观 Callier 后，按独立数据（SMPTE 1968 Tri-X 5233 / Plus-X 4231，ISPRS 2405）预测形状。RPL 留出：Tri-X 真实 / 模型 0.95–1.09（D 0.3–1.5），通过；HP5+ 仍从 1.13 升到 1.78，未修。T55h：独立证据只有 D ≈ 1 的量级——Ilford 电影负片 RMS（D-96）HP5 Plus 16、FP4 Plus 10，模型 14.6 / 9.8（0.91 / 0.98，在已知散布内）；三维晶体 σ–D 形状先验（SMPTE Tri-X 5233 / 4-X，p 0.32–0.44）与模型 HP5+（0.34）一致，RPL 的 HP5+（0.72）在所有独立数据之外。RPL 翻拍显示其 HP5+ 冲得更硬（γ 0.84 对 Tri-X 0.69），只解释一小部分（留出 1.10–1.56）。没有独立证据可改 HP5+ 的晶体群（`t55h`）。
   - **显式渲染的粗像素**（T55g）：像素 ≳ 4 µm 时中、小晶体落入计数档，不透明重叠被抹成部分透明，高密度的像素方差偏低（12 µm、净 D 1.5：−25%）。黑白 ≥ 2.85 µm 默认 closed_form（T55j：场按 k 严格缩放，阈值按等效像素 px/k；2.9 µm 的 closed / explicit σ 比 0.86–0.87（D-76）、0.81–0.84（Rodinal），在 3.0 µm 的种子间散布之内）；强制 explicit 时请用细像素。闭式解在等效像素 3 µm 附近比显式银粒的像素 σ 低 12–19%，这是 T55g 起接受的边界。
   - **分布尾巴**（T55f）：
     - 亮部负偏度来自冲印店影调的肩部（按本帧影调反求密度后消失）。
     - 对称的超额峰度（密度域 +0.15–0.3）伴随更大的局部方差起伏（子块方差 CV 0.21 对模型 0.17）。显式与 closed_form 都给不出，未归因。
     - 原生网格上显式与 closed_form 在 645 条件下都近乎正态。135 的细间距（6 µm 输出）上显式的每像素密度偏度 +0.15，closed_form ≈ 0。
   - Frontier 仍是 T51 的高斯光学 + 方盒 + USM（没有原生采样的证据）。
9. **EPFL 800T 的 2.7 倍（T54）**：集中在胶片侧，只出现在 EPFL / CineStill 800T，未归因，没有修正。RPL 彩色暗部（码值 40–130）胶片侧为 1.3–2.2，同样未归因。
   - T55i：这一差距跟输出码值走、不跟底片密度走，所以不是胶片的性质；胶片趾部、影调斜率估计、≥ 120 µm 的局部反差、景物纹理都已排除（`t55i`）。没有修正。
   - 彩负每层 σ(D) 的形状（T55i，Kodak 5219 / 5213 / 5207 / 5203）：模型在 D ≥ 1 下降得比 Kodak 少（R / G 偏粗 1.18–1.56），蓝层整体偏细（0.65–0.90）。RPL 的亮度胶片侧在这一方向上没有一致的信号（D 系数 −0.05…+0.78），不能作为修正依据；RPL 扫描的色度被冲印店平滑，每层的真实 σ_D 从这些 JPEG 里读不出来。
10. **感光度不随 k 变**：这是 T53 唯一的非物理假设。k ≥ 2 是假想乳剂（Tri-X k = 3 时涂银 11.6 g/m²）。
11. **照片的假设**：
    - 线性值与景物亮度成正比；
    - 景物在设计光源下照明；
    - grain 模式在速度点以下按速度点的斜率传递。
    - 冲印店影调只有 RPL Noritsu 一家（T55b）。帧间斜率四分位约 ±10%（黑白），彩色更散（R / G 的四分位到 +60%）；没有 Frontier 的底片密度影调。
    - grain 模式把照片当作这家冲印店的扫描，照片自己的影调若与之不同（比如相机 JPEG 的 S 形曲线），颗粒会按两者斜率之比偏差。
12. **渲染器**：
    - 视场边缘会少一圈团（T50 局限 5）；
    - 亚微米像素下，块边界丢失约 5% 的银团（T53 局限 7）；
    - 12 µm 及以上的整帧不受影响。

## 9. 与 filmlab 的关系

- `filmlab/grain.py` 重新导出 `silvergrain.constants / dye / silver` 的全部名字（含内部函数），只保留与 filmlab 胶片状态有关的 `apply` / `apply_silver`，以及进程级的 `SILVER_WORKERS`。
- `filmlab/materials.py` 的通用常数、Tri-X 曲线、黑白档案与显影液数据都从 `silvergrain/data` 读取。
- filmlab 全部已有输出与 T55 之前逐位相同：238 组（180 组与 HEAD 比较，另 58 组显式设定）。
- `tools/export_silvergrain_data.py`（在 filmlab 里）负责把彩色片档案导出成 `data/colour_films.json`。这是唯一的单向导出，本包不读 filmlab。
