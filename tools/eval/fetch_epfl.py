"""下载 EPFL 800T 配对 (第三方图像, 只放 scratchpad, 用完删除), 按清单 SHA256 校验。python3 fetch_epfl.py 目录 场景…"""
import csv, hashlib, re, subprocess, sys
from pathlib import Path
M = {r["scene_id"]: r for r in csv.DictReader(open(Path(__file__).with_name("epfl_800t_manifest.csv")))}


def get(i, f, sha):
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha: return True
    f.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "-L", "--max-time", "500", "--retry", "3", "-o", str(f), f"https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t"])
    return f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha


if __name__ == "__main__":
    for s in sys.argv[2:]:
        r = M[s]; a, b = re.findall(r"/d/([\w-]+)", r["download_url"])[:2]; d = Path(sys.argv[1])
        ok = [get(a, d / r["film_file"], r["film_sha256"]), get(b, d / r["raw_file"], r["raw_sha256"])]
        if not all(ok): ok = [get(b, d / r["film_file"], r["film_sha256"]), get(a, d / r["raw_file"], r["raw_sha256"])]
        print(s, ok, flush=True)
