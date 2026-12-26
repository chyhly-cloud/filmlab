"""T57 块边界: 分块 (16 行) 与整体渲染的行密度差 (docs/tasks/T57_FILM_ENTRY.md 第 5 节)。"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
from silvergrain import silver as S
from filmlab import generation
from filmlab.materials import bw_silver_film, silver_spec
generation.use("t51_bw")
sp=silver_spec(bw_silver_film("kodak_trix_400"),"BW-D76")
for k in (1.0,3.0):
    s=S.scale_silver(sp,k) if k!=1 else sp
    for px in (2.0,4.0,12.0):
        H=np.full((64,64),0.02); g="diffuse"; sub=16
        a=np.stack([S.render_silver(s,H,px,i,g,sub=sub,rows_per_task=16,workers=4) for i in range(24 if px<12 else 6)])
        b=np.stack([S.render_silver(s,H,px,i,g,sub=sub,rows_per_task=64) for i in range(24 if px<12 else 6)])
        D=lambda t:-np.log10(t.mean((0,2)))
        da,db=D(a),D(b); r=(da-db)
        print(f"k={k} px={px} max|T diff| {abs(a-b).max():.3f}  row dD by row-in-block:",np.round([r[j::16].mean() for j in range(16)],4),flush=True)
