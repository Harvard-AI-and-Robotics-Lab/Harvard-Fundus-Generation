"""make_fig2_v3.py : Figure 2 without any photograph of an institutional patient. Top row: reference photographs from public data sets
(RFMiD, CC BY 4.0; He et al. open ultra-widefield data set, figshare, CC BY 4.0), cropped to the fundus and padded to a square, no other
processing. Rows 2-4: SD 3.5, RetinaLogos and HFG images generated from one internal test record per column (synthetic images only).
Records were hand-picked among those whose requested finding the classifier detects in the HFG image (Youden threshold); for the
'no abnormal finding' column, among records for which no finding is detected in the HFG image."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
X=WORK + "eval/ext_baselines/"; P=WORK + "data/public/"
T=pd.read_parquet(X+"hfg_test/test9318.parquet"); T["stem"]=T.image_path.map(lambda p:p.split("/")[-1][:-4])
D=pd.read_parquet(X+"hfg_test/probs_test9318.parquet"); J=json.load(open(X+"hfg_test/thresholds.json")); F=J["findings"]; TY=dict(zip(F,J["T"]))
import re
PP=sorted(glob.glob(X+"gen_retinalogos/shard*/*/images/*.png")); off=np.cumsum([0]+[sum(1 for _ in open(X+f"shards/cap_{s}")) for s in range(7)])
RL={int(off[int(re.search(r"shard(\d)",p).group(1))]+int(p.split("/")[-1].split("_")[0])):p for p in PP}
COLS=[("Drusen","drusen",8439,"rfmid/raw/Evaluation_Set/Evaluation_Set/Validation/434.png","RFMiD: drusen"),
      ("Optic disc cupping","glaucoma_cupping",108,"rfmid/raw/Training_Set/Training_Set/Training/54.png","RFMiD: optic disc cupping"),
      ("Laser photocoagulation\nscars","laser_photocoag",850,"rfmid/raw/Evaluation_Set/Evaluation_Set/Validation/3.png","RFMiD: laser scars"),
      ("Laser photocoagulation\nscars","laser_photocoag",7307,"ouwfd/raw/Original UWF Image/DR/DR-081.jpg","He et al.: diabetic retinopathy"),
      ("Retinal detachment","retinal_detachment",2261,"ouwfd/raw/Original UWF Image/RD/RD-015.jpg","He et al.: retinal detachment"),
      ("No abnormal finding",None,4239,"ouwfd/raw/Original UWF Image/Healthy/Healthy-100.jpg","He et al.: healthy")]
def pub(p,s=512):
    im=Image.open(P+p).convert("RGB"); im.thumbnail((1400,1400)); a=np.asarray(im); ys,xs=np.where(a.max(2)>20); im=im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    w,h=im.size; k=max(w,h); c=Image.new("RGB",(k,k)); c.paste(im,((k-w)//2,(k-h)//2)); return c.resize((s,s),Image.LANCZOS)
gen={"SD 3.5":lambda i:X.replace("ext_baselines/","gen_eval_base/gen_base_cfg3/")+T.stem[i]+".png","RetinaLogos":lambda i:RL[i],"HFG":lambda i:X+f"gen_hfg_test/{T.stem[i]}.jpg"}
key={"SD 3.5":"sd35","RetinaLogos":"retinalogos","HFG":"hfg"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7})
W=180/25.4; fig,ax=plt.subplots(4,6,figsize=(W,W*0.725)); plt.subplots_adjust(left=0.035,right=0.999,top=0.905,bottom=0.003,wspace=0.03,hspace=0.03)
for c,(lab,f,i,p,src) in enumerate(COLS):
    cam=T.meta[i].split(";")[0].replace(" fundus photograph","").split(",")[0].replace(" 200-degree","")
    ax[0,c].set_title(f"{lab}\n{cam}",fontsize=6,pad=3); ax[0,c].imshow(pub(p))
    ax[0,c].text(0.5,0.02,src,transform=ax[0,c].transAxes,ha="center",va="bottom",fontsize=5.2,color="white",bbox=dict(fc="black",ec="none",alpha=0.55,pad=1.2))
    for r,(name,fn) in enumerate(gen.items(),1):
        ax[r,c].imshow(Image.open(fn(i)).convert("RGB").resize((512,512),Image.LANCZOS))
        if f:
            d=D[f"p_{key[name]}_{f}"][i]>=TY[f]; assert name!="HFG" or d
            ax[r,c].text(0.98,0.02,"detected" if d else "not detected",transform=ax[r,c].transAxes,ha="right",va="bottom",fontsize=5.2,color="white",bbox=dict(fc="black",ec="none",alpha=0.55,pad=1.2))
for r,n in enumerate(["Public reference","SD 3.5","RetinaLogos","HFG"]): ax[r,0].text(-0.06,0.5,n,transform=ax[r,0].transAxes,rotation=90,ha="center",va="center",fontsize=7.5,fontweight="bold")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.text(0.035+0.482*0.5,0.985,"Conventional cameras",ha="center",va="top",fontsize=8,fontweight="bold"); fig.text(0.035+0.482*1.5,0.985,"Ultra-widefield",ha="center",va="top",fontsize=8,fontweight="bold")
fig.savefig("Figure2.png",dpi=600); fig.savefig("Figure2.pdf",dpi=600); fig.savefig("Figure2_preview.jpg",dpi=200)
for c in COLS: print(c[2],"|",T.text[c[2]].split(";")[0],"|",T.meta[c[2]].split(";")[0])
