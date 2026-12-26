"""T57 相机 JPEG 影调曲线实测: raw.pixls.us (CC0) 的 RAW 与它自己内嵌的机内 JPEG。逐个下载、测量、删除, 只留曲线。
    python tools/eval/t57/camera_curve.py 工作目录       # 工作目录里要有 repo.json (见下), 写 crf.npy
    python tools/eval/t57/camera_curve.py 工作目录 --write   # crf.npy → filmlab/data/camera_jpeg_curve.json
repo.json: curl "https://raw.pixls.us/json/getrepository.php?set=all"。选片按上传日期取各机型最新的一个, 所以目录更新后选到的文件会变。"""
import json,re,io,os,sys,html,subprocess,urllib.parse,collections,warnings
import numpy as np
warnings.filterwarnings("ignore")
T=sys.argv[1]
CODES=np.array([6,10,16,24,32,40,50,60,72,86,100,118,136,154,172,190,206,220,232,240,246,250])
dec=lambda v: np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
def pick(per):
    rows=json.load(open(f"{T}/repo.json"))["data"]; by=collections.defaultdict(list)
    for r in rows:
        if "publicdomain/zero" not in r[5]: continue
        m=re.search(r"href='([^']+)'.*?\(([\d.]+)MB\)",r[7]); 
        if not m or not 2<float(m[2])<48: continue
        by[r[0]].append((r[6],r[1],r[2],html.unescape(m[1]),float(m[2])))
    out=[]
    for mk,l in by.items():
        seen=set()
        for x in sorted(l,reverse=True):
            if x[1] in seen: continue
            seen.add(x[1]); out.append((mk,)+x)
            if len(seen)>=per.get(mk,per["*"]): break
    return out
def box(a,w,h):
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(a[...,c].astype(np.float32)).resize((w,h),Image.BOX)) for c in range(3)],-1)
def job(it):
    import rawpy
    from PIL import Image
    mk,date,model,mode,url,mb=it; f=f"{T}/{abs(hash(url))}{os.path.splitext(url)[1]}"
    u=urllib.parse.quote(url,safe=":/")
    try:
        subprocess.run(["curl","-sS","-m","240","--retry","2","-o",f,u],check=True,capture_output=True)
        r=rawpy.imread(f); t=r.extract_thumb()
        if t.format!=rawpy.ThumbFormat.JPEG: return mk,model,"no-jpeg",None
        im=Image.open(io.BytesIO(t.data)).convert("RGB")
        if max(im.size)<600: return mk,model,f"small {im.size}",None
        lin=r.postprocess(gamma=(1,1),no_auto_bright=True,output_bps=16,use_camera_wb=True,half_size=True,highlight_mode=rawpy.HighlightMode.Clip).astype(float)/65535
        J=dec(np.asarray(im,float)/255); best=None; clip=(lin.max(-1,keepdims=True)>.97).astype(float).repeat(3,2)
        for k in range(4):
            Jk=np.rot90(J,k); h,w=Jk.shape[:2]; H,W=lin.shape[:2]
            if (h>w)!=(H>W): continue
            s=min(H/h,W/w); hh,ww=int(h*s),int(w*s); y0,x0=(H-hh)//2,(W-ww)//2
            n=120; nw,nh=(n,round(n*hh/ww)) if ww>hh else (round(n*ww/hh),n)
            a=box(lin[y0:y0+hh,x0:x0+ww],nw,nh); c=box(clip[y0:y0+hh,x0:x0+ww],nw,nh)[...,0]; b=box(Jk,nw,nh)
            v=np.log2(np.clip(a.mean(-1),1e-5,None)); u_=np.log2(np.clip(b.mean(-1),1e-4,None)); q=np.corrcoef(np.argsort(np.argsort(v.ravel())),np.argsort(np.argsort(u_.ravel())))[0,1]
            if best is None or q>best[0]: best=(q,a,b,c)
        q,a,b,c=best
        if q<.975: return mk,model,f"corr {q:.3f}",None
        # 局部均匀的块 (对准误差影响小)
        ly=np.log2(np.clip(b.mean(-1),1e-4,None)); g=np.hypot(*np.gradient(ly)); ok=(g<np.percentile(g,60))&(c<.02)
        L=np.array([.2126,.7152,.0722]); res={}
        for nm,(xa,ya) in dict(Y=(a@L,b@L),rgb=(a.reshape(-1,3),b.reshape(-1,3))).items():
            m=ok if nm=="Y" else np.repeat(ok.reshape(-1,1),3,1); x=np.log2(np.clip(xa[m],1e-6,None)); y=ya[m]
            e=dec(CODES/255.); half=1.16; cur=[]
            for ce in e:
                s=(y>ce/half)&(y<ce*half); cur.append(np.median(x[s]-np.log2(np.clip(y[s],1e-6,None)/ce)*.8) if s.sum()>=12 else np.nan)
            res[nm]=np.array(cur)
        return mk,model,f"ok {q:.3f}",res
    except Exception as ex: return mk,model,"ERR "+repr(ex)[:80],None
    finally:
        if os.path.exists(f): os.remove(f)
def write():
    from pathlib import Path
    R=np.load(f"{T}/crf.npy",allow_pickle=True); X=np.array([r[2]["rgb"]-r[2]["rgb"][11] for r in R])
    q=lambda p:[round(float(v),3) for v in np.nanpercentile(X,p,0)]
    assert (np.diff(q(50))>0).all()
    f=Path(__file__).resolve().parents[3]/"filmlab/data/camera_jpeg_curve.json"
    f.write_text(json.dumps(dict(note="相机机内 JPEG 的影调曲线: sRGB 码值 → 场景曝光 (相对码值 118 的档数)。raw.pixls.us (CC0) 的 RAW 与它自己内嵌的 JPEG, "
      "每台相机一条曲线, 逐通道合并, 取各相机的中位数。测量: tools/eval/t57/camera_curve.py; 说明: docs/tasks/T57_FILM_ENTRY.md",
      codes=CODES.tolist(),stops=q(50),q25=q(25),q75=q(75),n=[int(v) for v in np.isfinite(X).sum(0)],
      cameras=sorted(f"{r[0]} {r[1]}" for r in R)),ensure_ascii=False,indent=1))
if __name__=="__main__" and "--write" in sys.argv: write()
elif __name__=="__main__":
    from multiprocessing import Pool
    big={"Canon":6,"Nikon":6,"Sony":6,"Fujifilm":5,"Panasonic":5,"Olympus":4,"OM Digital Solutions":3,"Apple":6,"Google":4,"Samsung":4,"Leica":3,"Pentax":4,"Ricoh":3,"*":1}
    P=pick(big); print(len(P),sum(p[5] for p in P),"MB",flush=True); out=[]
    with Pool(3) as p:
        for r in p.imap_unordered(job,P):
            print(*r[:3],flush=True)
            if r[3]: out.append((r[0],r[1],r[3]))
    np.save(f"{T}/crf.npy",np.array(out,dtype=object),allow_pickle=True)
