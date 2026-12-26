"""锁定的配方存取。<名>.json: 每层每类晶体的尺寸与银量、成色剂与 DIR 倍数、显影动力学、吸收染料, 全部写明; <名>_optics.npz: 该配方的光子追踪结果 (每类晶体的直接 / 返回吸收分布)。"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import develop as V, recipe as R

DATA = Path(__file__).with_name("data")


def _path(name, tail=""): p = Path(name); return p if p.suffix else DATA / f"{name}{tail}.json"


def save(name, b, absorbed, **info):
    """b: joint.build() 的结果 dict(stack, absorber, kin, film)。info: 任何可写进 json 的说明"""
    d = dict(info, stack=[asdict(l) for l in b["stack"]], absorber=b["absorber"], kinetics=asdict(b["kin"]), film={k: list(v) if isinstance(v, tuple) else v for k, v in b["film"].items()}, absorbed=absorbed); _path(name).write_text(json.dumps(d, ensure_ascii=False, indent=1, default=lambda x: np.asarray(x).tolist()) + "\n")


def load(name):
    """→ dict(stack, absorber, kin, film, absorbed, info)"""
    d = json.loads(_path(name).read_text()); stack = tuple(R.Layer(**{**l, "crystals": tuple(R.Crystal(**c) for c in l["crystals"]), "mask": tuple(l["mask"])}) for l in d.pop("stack")); film = {k: tuple(v) if isinstance(v, list) else v for k, v in d.pop("film").items()}
    return dict(stack=stack, absorber=d.pop("absorber"), kin=V.Kinetics(**d.pop("kinetics")), film=film, absorbed=d.pop("absorbed"), info=d)


def make(b): return V.Film(b["stack"], V.COUPLERS, b["absorbed"], **b["film"]), b["kin"]


def save_optics(name, s): np.savez_compressed(_path(name).with_name(_path(name).stem + "_optics.npz"), wl=np.asarray(s["wl"]), names=np.array(s["names"]), hist=np.asarray(s["hist"], np.float32), escape=np.asarray(s["escape"], np.float32))


def load_optics(name): z = np.load(_path(name).with_name(_path(name).stem + "_optics.npz")); return dict(wl=z["wl"], names=[str(x) for x in z["names"]], hist=z["hist"].astype(float), escape=z["escape"])
