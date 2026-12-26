"""T68 第 11.4 节: 夜景反解在高曝光处是否可信。平滑格上 反解曝光 z ÷ 模型曝光 H (直接 + 旧核光晕), 离灯 > 340 µm 处没有明显光晕, 应为 1。
FILMLAB_DATA=… python3 night_tone.py 存档目录 通量目录 输出.npz     → 每帧 (反解 3, 模型 3, 直接 3, 离灯 µm, 扫描 3, 旧核光晕), 并打印绿层的偏差"""
import glob, os, sys, warnings, numpy as np
from dataclasses import replace
warnings.filterwarnings("ignore"); from pathlib import Path; R0=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(R0/"tools/eval/t68"),str(R0/"tools/eval"),str(R0)]
def job(a):
    tr,fl,sid=a; import night_test as nt, oracle_timing as ot
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
    from scipy.signal import fftconvolve
    from filmlab import camera, film, generation, rawio
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    generation.use("t62_base"); Z=np.load(glob.glob(f"{tr}/{sid}_*.npz")[0]); inp=Z["inp"].astype(float); px=float(Z["px_um"]); real=Z["real"].astype(float); rawp=ot.sources(sid)[0]
    e=Engine(Params(**{**recipe("cinestill_800t"),"camera":camera.for_raw(rawp),"timing":"frame","roll":None,"grain":0})); e.px_um=px
    Sx=np.clip(e._halo_source(e.halo,e.p.camera.observe(inp,e._scene_spec)),0,None)[...,0]
    H0=10.0**(Z["logH"].astype(float)-(e.log_k-e.e.speed_loss+e.layer_cal))*(1-Z["halo_frac"].astype(float))
    F=np.load(f"{fl}/flux_{sid}.npz"); h,w=Sx.shape; s=w/F["L"].shape[1]; yy,xx=np.mgrid[:h,:w]; Lm=F["L"][np.clip(((yy+.5)/s).astype(int),0,F["L"].shape[0]-1),np.clip(((xx+.5)/s).astype(int),0,F["L"].shape[1]-1)]
    dist=edt(Lm==0)*px; n,rho,amp=nt.KER["旧"]; K=amp*film.layer_halation_kernel(px,replace(e.v,forward=n),rho); m=K.shape[0]//2; B=np.maximum(fftconvolve(np.pad(Sx,m,mode="edge"),K,mode="valid"),0)
    H=H0+B[...,None]*np.array([1,nt.GAM,0]); sm=np.hypot(*np.gradient(gaussian_filter(np.log2(np.maximum(H0[...,1],1e-5)),1)))<.12; okr=np.isfinite(real).all(-1)&sm&(real.max(-1)<.95)&(real.min(-1)>.002)
    inv,ev,x0,dL,_=nt.tone(e,px,H,real,(dist>700)&np.isfinite(real).all(-1)&sm); b=4; hh,ww=h//b*b,w//b*b
    blk=lambda q: q[:hh,:ww].reshape(hh//b,b,ww//b,b,-1).mean((1,3)); fr=blk(okr.astype(float))[...,0]>.99; d=blk(dist)[...,0]; R,HH,DD,BB=blk(np.nan_to_num(real)),blk(H),blk(H0),blk(B)[...,0]; rg=np.random.default_rng(0); o=[]
    for lo,hi,N in ((90,160,250),(160,340,250),(340,700,250),(700,1500,350),(1500,1e9,350)):
        y,x=np.nonzero(fr&(d>=lo)&(d<hi)); k=rg.permutation(len(y))[:N]
        for i,j in zip(y[k],x[k]): o.append((*inv(R[i,j],HH[i,j]),*HH[i,j],*DD[i,j],d[i,j],*R[i,j],BB[i,j]))
    return sid,ev,np.array(o)
if __name__=="__main__":
    import multiprocessing as mp; tr,fl,out=sys.argv[1:4]; import night_test as nt; D={}
    with mp.get_context("spawn").Pool(3,maxtasksperchild=1) as p:
        for sid,ev,o in p.imap(job,[(tr,fl,s) for s in nt.JUDGE+nt.REPORT]): D[sid]=o; D["ev_"+sid]=ev; print(sid,ev,len(o),flush=True)
    np.savez(out,**D); b=np.arange(-1,4.1,.5); print("按反解绿层曝光 (场景单位, 档): 模型 ÷ 反解 (档, 格数)", " ".join(f"{a:+.1f}".rjust(11) for a in b[:-1]))
    for s in nt.JUDGE+nt.REPORT:
        A=D[s]; A=A[(A[:,:9]>1e-4).all(1)&(A[:,9]>=340)]; z,d=np.log2(A[:,1]),np.log2(A[:,4]/A[:,1]); q=[d[(z>=a)&(z<a+.5)] for a in b[:-1]]; print(s," ".join(("%+.2f (%d)"%(np.median(v),len(v)) if len(v)>=6 else "·").rjust(11) for v in q))
