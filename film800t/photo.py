"""T73: 一张真实照片走完整的物理模拟。

现行链的 S0/S1 (相机 → 每类光源下三个感色层的直接曝光)
→ 光在乳剂和片基里怎么走 (光子追踪: 每类晶体各自的直接光与返回光)
→ 每个像素里哪些晶体能显影 (个数有起伏, 这就是颗粒)
→ 反应–扩散显影 (氧化显影剂、成色剂、DIR 抑制剂; 抑制剂在画面方向也扩散)
→ 三种染料
→ 现行链的 S4 (扫描仪与冲印店; 灰卡走同一套物理, 冲印店按它定光)。

只作研究, 不进默认出片。没有从真实 800T 扫描取任何数。"""
from dataclasses import dataclass, field, replace

import numpy as np

from filmlab import chemistry, film, spectral
from filmlab.engine import FILM_FORMATS, GRAY, Engine, Negative                                                # noqa: F401
from filmlab.stocks import WAVELENGTHS

from . import develop as V, identify as I, image as M, optics as O, recipe as R

FAST = {"R": "快青", "G": "快品", "B": "快黄-平板"}


@dataclass
class Stock800:
    """反推锁定的配方 + 光子追踪的吸收分布 (wl, names, hist)"""
    film: object
    kin: object
    sol: dict
    process: object = V.C41
    ref: np.ndarray = field(default=None)                                       # 参考光 (3200 K) 在 sol["wl"] 上的光子谱

    def __post_init__(self):
        self.ref = I.photons_per_lxs(np.asarray(self.sol["wl"], float), 3200) * np.gradient(np.asarray(self.sol["wl"], float)); self.names = list(self.sol["names"])

    def photons(self, spec):
        """引擎的光源光谱 (81 点, 能量) → sol["wl"] 上的光子谱"""
        w = np.asarray(self.sol["wl"], float); return np.interp(w, WAVELENGTHS, np.asarray(spec, float) * WAVELENGTHS) * np.gradient(w)

    def absorb(self, spectrum):
        """→ dict 晶体名 → (直接, 返回) 吸收分布 (环), 各自除以该光谱下快层的直接吸收, 再对参考光归一: 直接总量 = 该类晶体的曝光 ÷ 本层曝光"""
        q, r = (np.einsum("l,lcdr->cdr", s, self.sol["hist"]) for s in (spectrum, self.ref)); out = {}
        for _, c in self.film.classes:
            j, f = self.names.index(c.name), self.names.index(FAST[c.record]); base = r[j, 0].sum() / r[f, 0].sum() * q[f, 0].sum(); out[c.name] = q[j] / max(base, 1e-30)
        return out

    def uniform(self, Hrec, spectrum, halo=True):
        """大面积均匀曝光 (n, 3; lx·s) → 净峰值密度 (n, C M Y)。大面积里返回光全部收到"""
        a = self.absorb(spectrum); Hrec = np.atleast_2d(Hrec); S = self.film.silver({c.name: Hrec[:, "RGB".index(c.record)] * (a[c.name][0].sum() + (a[c.name][1].sum() if halo else 0)) for _, c in self.film.classes})
        return V.density(V.develop(self.film, S, self.kin, self.process)) - self.dark()

    def dark(self):
        k = f"_dark{self.process}"
        if k not in self.__dict__: self.__dict__[k] = V.density(V.develop(self.film, self.film.silver({n: np.full(1, 1e-9) for n in self.film.absorbed}), self.kin, self.process))[0]
        return self.__dict__[k]


class PhysicalEngine(Engine):
    """现行链的引擎, 把 S1 的散射与光晕、S2 的显影、颗粒换成物理模拟; 其余 (相机、光源、测光、扫描仪、冲印店) 不动。"""

    def __init__(self, p, stock, halo=True, procs=4, verbose=False):
        self.phys, self.with_halo, self.procs, self.verbose = stock, halo, procs, verbose; super().__init__(p)

    # 引擎单位 → lx·s
    def _lx(self, H_lin): return 10.0 ** (self._log_exposure(np.maximum(H_lin, 1e-9)) + V.LOGH_0)

    def _state(self, D):
        """净峰值密度 (…, C M Y) → FilmState"""
        d = np.maximum(np.asarray(D, np.float32), 0) / I.PEAK.astype(np.float32); z = np.zeros_like(d); return chemistry.FilmState(latent=None, halide=z, silver=z, dye=d, coupler=None, remjet=False, dye_agent=self.phys.process.agent)

    def _develop(self, logH, blur_px=0.0):
        logH = np.asarray(logH, float); return self._state(self.phys.uniform(10.0 ** (logH.reshape(-1, 3) + V.LOGH_0), self.phys.ref, self.with_halo).reshape(logH.shape))

    def _gray_state(self, actual_light=False, rgb=None):
        if rgb is None: rgb = np.full((1, 3), GRAY) * (self._ill_scene if actual_light else 1.0)
        H = self._expose_lin(np.asarray(rgb, float).reshape(1, 3), self.M if actual_light else self.M_ref); spec = self._scene_spec if actual_light else spectral.illuminant(self.e.stock.reference_illuminant)
        return self._state(self.phys.uniform(self._lx(H), self.phys.photons(spec), self.with_halo))

    def _lights(self, rgb):
        """S0/S1: (光源光谱, 该光源照到的那部分直接曝光 (引擎单位)) 逐类给出; 与 Engine._expose_mixed 同一套分类与映射"""
        from scipy.ndimage import zoom

        from filmlab import lights
        e, p = self.e, self.p; h, w = rgb.shape[:2]
        if p.scene_lights != "auto" or min(h, w) < 32:
            x = rgb if p.camera is None or self._scene_daylight else p.camera.observe(rgb, self._scene_spec, "measured_artificial" in p.corrections); yield self._scene_spec, self._expose_lin(x, self.M); return
        f = max(1, int(max(h, w) / 400)); small = rgb[::f, ::f]; scale = .08 * max(small.shape[:2]); ill = lights.illumination_map(small, scale); W0 = lights.class_weights(ill, feas=lights.feasibility(small, scale)); W = zoom(W0, (h / W0.shape[0], w / W0.shape[1], 1), order=1)[:h, :w]
        members = lights.nearest_members(ill, W0) if p.light_member == "nearest" else lights.pick_members(self.v.frame_seed); self.light_mix = {}
        for k, c in enumerate(lights.classes()):
            share = float(W[..., k].mean()); self.light_mix[c.name] = (members[c.key][0], share)
            if share < .003: continue
            spec = members[c.key][1]; m = "spectral" if c.key == "daylight" else ("linear_wp" if "linear_white" in p.corrections else "linear")
            if m != "spectral": m += "_xyz" if "xyz_exposure" in p.corrections else "_bxyz" if "blue_xyz" in p.corrections else ""
            if ("measured_daylight" if c.key == "daylight" else "measured_artificial") in p.corrections and p.lens_filter is None: m = "measured"
            x = rgb if p.camera is None or c.key == "daylight" else p.camera.observe(rgb, spec, "measured_artificial" in p.corrections); yield spec, W[..., k][..., None] * film.expose(x, film.exposure_response(e.stock, spec, p.lens_filter, m)) * 2.0 ** p.exposure_ev

    def expose(self, rgb):
        """→ dict 晶体名 → 曝光图 (lx·s, 含散射与光晕), 各光源分开算再相加。画幅以外没有光 (片门挡住)"""
        from scipy.fft import irfft2, next_fast_len, rfft2
        h, w = rgb.shape[:2]; m = int(3000 / self.px_um); hh, ww = next_fast_len(h + m), next_fast_len(w + m, real=True); f = M._freq(hh, ww, self.px_um); F = {c.name: 0 for _, c in self.phys.film.classes}; g = 10.0 ** (self.log_k - self.e.speed_loss + self.layer_cal + V.LOGH_0)
        for spec, H in self._lights(rgb):
            a = self.phys.absorb(self.phys.photons(spec)); T = [rfft2(np.asarray(np.maximum(H[..., c], 0) * g[c] * 2.0 ** self.p.scene_ev, np.float32), (hh, ww), workers=4) for c in range(3)]
            for _, c in self.phys.film.classes: d, r = a[c.name]; t = M.transfer(d, 1.0, f) + (M.transfer(r, 1.0, f) if self.with_halo else 0); F[c.name] = F[c.name] + T["RGB".index(c.record)] * t.astype(np.float32)
        return {n: np.maximum(irfft2(q, (hh, ww), workers=4)[:h, :w], 0).astype(np.float32) for n, q in F.items()}

    def develop_negative(self, rgb_lin, *, incident_sources=(), trace=None, seed=0, grain=True, cloud=True):
        import time
        say = lambda *a: print(*a, flush=True) if self.verbose else None; h, w = rgb_lin.shape[:2]; self.px_um = self.frame_long_mm() * 1000.0 / max(h, w); t = time.time()
        H = self.expose(rgb_lin); say("曝光", round(time.time() - t, 1), "s"); t = time.time(); S = M.silver(self.phys.film, H, self.px_um, np.random.default_rng(seed) if grain else None); say("潜影", round(time.time() - t, 1), "s"); t = time.time()
        D = M.develop_image(self.phys.film, self.phys.kin, S, self.px_um, self.phys.process, procs=self.procs); say("显影", round(time.time() - t, 1), "s")
        if cloud: D = self._clouds(D)
        st = self._state(D); self.state = st
        if trace is not None: trace.update(exposure=H, silver=S, density=D)
        return Negative(film=self.e, state=st, spectral=self._transmittance, log_exposure=None, light_weights=None, light_mix=getattr(self, "light_mix", None), base=self._transmittance_base())

    def _clouds(self, D):
        """染料云: 氧化显影剂在画面方向的扩散 (取中灰处的扩散长度)"""
        from scipy.fft import irfft2, rfft2
        h, w = D.shape[:2]; f = M._freq(h, w, self.px_um); g = np.r_[0, np.geomspace(.5, max(f.max(), 1), 60)]; o = V.develop(self.phys.film, self.phys.film.silver({n: np.full(1, 10.0 ** V.LOGH_0) for n in self.phys.film.absorbed}), self.phys.kin, self.phys.process); T = V.cloud(self.phys.film, self.phys.kin, self.phys.process, o, g)
        return np.stack([irfft2(rfft2(D[..., c], workers=4) * np.interp(f, g, T[c]).astype(np.float32), (h, w), workers=4) for c in range(3)], -1)


def load(name="recipe_5219"):
    """锁定的配方 (store.save 存的 json 与 npz) → 在 C-41 里冲洗的 800T"""
    from . import store
    b = store.load(name); f, k = store.make(b); return Stock800(f, k, store.load_optics(name), replace(V.C41, rate=b["info"]["cd4_ratio"]))
