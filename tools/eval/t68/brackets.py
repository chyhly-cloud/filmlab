"""T68 第 11.4 节 有效性三: 眩光法给的灯光通量 (上限 / 测得) 对包围曝光的真值。只用数码, 绿通道, 半尺寸像素。需要 opencv。
python3 brackets.py EPFL数码目录 通量目录     (短曝光帧见 ../epfl_night_brackets.json) → 通量目录/brk.npz 并打印"""
import sys, numpy as np
from pathlib import Path; R0=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R0/"tools/eval/t68"),str(R0)]
import bulb, cv2
from scipy.ndimage import binary_dilation, find_objects, map_coordinates, uniform_filter
def gray(a): g=np.log1p(np.maximum(a.mean(-1),0)*100); g=g/np.percentile(g,99.5); return cv2.createCLAHE(3.0,(12,12)).apply((np.clip(g,0,1)*255).astype(np.uint8))
def warp_to(a,b,k):                                                              # b (短曝光, 亮度已乘 k) 对到 a
    o=cv2.ORB_create(12000,fastThreshold=5); ka,da=o.detectAndCompute(gray(a),None); kb,db=o.detectAndCompute(gray(b*k),None); m=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db,da,k=2); m=[p for p,q in (x for x in m if len(x)==2) if p.distance<.8*q.distance]
    H,ok=cv2.findHomography(np.float32([kb[x.queryIdx].pt for x in m]),np.float32([ka[x.trainIdx].pt for x in m]),cv2.RANSAC,1.5); return H,int(ok.sum())
def main(D,FL):
    out={}; D=f"{D}/P1480"
    for sid,n0,alts in (("R1-05-6",506,((505,1),(508,2),(507,3))),("R1-00-1",514,((515,1),))):
        a,sa=bulb.raw_half(f"{D}{n0}.RW2"); a,sa=a.astype(float),sa.any(-1); F=np.load(f"{FL}/flux_{sid}.npz"); L,T=F["L"],F["T"]; h,w=sa.shape; obj=find_objects(L); best={}
        for n,dv in alts:
            b,sb=bulb.raw_half(f"{D}{n}.RW2"); b,sb=b.astype(float),sb.any(-1); k=2.0**dv; H,inl=warp_to(a,b,k); W=lambda q,fl: cv2.warpPerspective(q.astype(np.float32),H,(w,h),flags=fl,borderValue=np.nan); bw=W(b[...,1],cv2.INTER_LINEAR)*k; sw=np.nan_to_num(W(sb.astype(float),cv2.INTER_LINEAR),nan=1)>.02
            I0,I1=uniform_filter(a[...,1],5),uniform_filter(np.nan_to_num(bw),5); ok=~binary_dilation(sa,iterations=4)&~binary_dilation(sw,iterations=4)&(I0>.05)&(I0<.6)&np.isfinite(bw); r=I1[ok]/I0[ok]; print(f"{sid} ← P1480{n} (−{dv} 档) 内点 {inl} | 未截断处 短×2^Δ ÷ 主: 中位 {np.median(r):.3f} 四分位 [{np.quantile(r,.25):.3f}, {np.quantile(r,.75):.3f}]")
            for t in T:
                j=int(t[0]); sl=obj[j-1]; p=5; y0,y1,x0,x1=max(sl[0].start-p,0),min(sl[0].stop+p,h),max(sl[1].start-p,0),min(sl[1].stop+p,w); own=L[y0:y1,x0:x1]==j; reg=binary_dilation(own,iterations=3)&((L[y0:y1,x0:x1]==0)|own)
                v=bw[y0:y1,x0:x1][reg]
                if not np.isfinite(v).all(): continue
                ex=float(v.sum()-np.minimum(a[y0:y1,x0:x1,1],1)[reg].sum()); st=int((sw[y0:y1,x0:x1]&reg).sum()); best[j]=(dv,ex,st)                       # 最短的一帧覆盖前面的
        out[sid]=np.array([(*t,*best.get(int(t[0]),(np.nan,np.nan,np.nan))) for t in T])
    np.savez(f"{FL}/brk.npz",**out); return out
if __name__=="__main__":
    for sid,T in main(*sys.argv[1:3]).items():
        T=T[np.isfinite(T[:,12])]; x=T[:,12]/T[:,3]; kn=T[:,13]==0; lum=lambda q: np.log2(np.maximum(T[:,3]*q/T[:,1],0)+1); print(sid,"灯",len(T),"短帧里不再过曝",kn.sum(),"| 上限 < 真值",int((T[kn,8]<x[kn]).sum()),"盏, 上限 < 下限",int(np.nansum(T[~kn,8]<x[~kn])),"盏")
        for a,b in ((0,80),(80,160),(160,400),(400,1e9)):
            k=(T[:,2]>=a)&(T[:,2]<b)&kn
            if k.sum()>=3: print(f"  {a}–{b:.0f} µm n {k.sum()}: 真实亮度 {np.median(lum(x)[k]):.2f} 档, 先验 {np.median(lum(np.ones(len(T)))[k]):.2f} 档")
