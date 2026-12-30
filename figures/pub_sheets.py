"""pub_sheets.py : contact sheets of public reference photographs for Figure 2 (RFMiD for conventional cameras; the open ultra-widefield data
set of He et al. for Optos), 18 sharpest per label after an exposure filter, each cropped to the fundus bounding box and padded to a square."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
R=WORK + "data/public/"
def sq(p,s=384):
    im=Image.open(p).convert("RGB"); im.thumbnail((900,900)); a=np.asarray(im); m=a.max(2)>20; ys,xs=np.where(m)
    if len(ys): im=im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    w,h=im.size; k=max(w,h); c=Image.new("RGB",(k,k)); c.paste(im,((k-w)//2,(k-h)//2)); return c.resize((s,s),Image.LANCZOS)
def q(im):
    g=np.asarray(im.convert("L"),float); m=g>25; lap=np.asarray(im.convert("L").filter(ImageFilter.Kernel((3,3),[0,1,0,1,-4,1,0,1,0],scale=1,offset=128)),float)-128
    return float(lap[m].var()), float(g[m].mean())
L=pd.concat([pd.read_csv(f).assign(dir=os.path.dirname(f)) for f in glob.glob(R+"rfmid/raw/*/*/*.csv")]); L.columns=[c.strip("﻿") for c in L.columns]
def rf(r):
    d=[x for x in glob.glob(r.dir+"/*/") ][0]; return f"{d}{int(r.ID)}.png"
sets={}
for lab in ("DN","ODC","LS","CRS"):
    c=[x for x in L.columns if x not in ("ID","Disease_Risk","dir")]; S=L[(L[lab]==1)&(L[c].sum(1)<=(1 if lab!="LS" else 2))]; sets["rfmid_"+lab]=[rf(r) for r in S.itertuples()]
for lab in ("RD","DR","Healthy"): sets["ouwfd_"+lab]=sorted(glob.glob(R+f"ouwfd/raw/Original UWF Image/{lab}/*.jpg"))
for k,ps in sets.items():
    rows=[]
    for p in ps:
        if not os.path.exists(p): continue
        im=sq(p,384); s,b=q(im)
        if 45<=b<=185: rows.append((p,s))
    rows=sorted(rows,key=lambda x:-x[1])[:18]; fig,ax=plt.subplots(3,6,figsize=(15,7.7)); plt.subplots_adjust(left=0.002,right=0.998,top=0.955,bottom=0.002,wspace=0.02,hspace=0.02); fig.suptitle(f"{k} | {len(ps)} images with this label",fontsize=11,y=0.995)
    for j,a in enumerate(ax.ravel()):
        a.axis("off")
        if j<len(rows): a.imshow(sq(rows[j][0],384)); a.text(0.02,0.98,os.path.basename(rows[j][0]),transform=a.transAxes,va="top",fontsize=9,color="white",bbox=dict(fc="black",ec="none",alpha=0.6,pad=1.5))
    fig.savefig(f"pub_{k}.jpg",dpi=80); plt.close(fig); print(k,len(ps),[os.path.relpath(r[0],R) for r in rows[:18]],flush=True)
