"""v3: Figure 1 (design with icons, numbered steps), Figure 3 (SD 3.5 vs HFG; synthetic bars with the real-photograph value as reference mark), Figure 4 (five encoders)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse, Polygon
from PIL import Image
import sys; sys.path.insert(0,REPO + "lib"); from common_names import NM
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":0.7,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
G=WORK; BL,OR,LG,DK,PK="#0072B2","#D55E00","#D9D9D9","#3B4A5A","#CC79A7"
# ================= Figure 4 =================
b=json.load(open(G+"downstream/boot/boot_r10.json"))
ENC=[("orig","Original EVA02-CLIP",LG,""),("real1","Real 6K",BL,""),("syn-only","HFG synthetic",OR,""),("real1+syn","Real 6K + HFG synthetic",PK,""),("real10","Real 60K","white","///"),("real10+syn","Real 60K + HFG synthetic","#FBD9B5","///")]
DS=[("APTOS2019","APTOS\n2019"),("DDR","DDR"),("IDRID","IDRiD"),("MESSIDOR2","MESSI-\nDOR-2"),("Glaucoma_fundus","Glaucoma\nFundus"),("PAPILA","PAPILA"),("LAG","LAG"),("JSIEC","JSIEC"),("Retina","Retina"),("RFMiD","RFMiD"),("OUWFD","OUWFD")]
fig=plt.figure(figsize=(180/25.4,95/25.4)); g=fig.add_gridspec(1,2,width_ratios=[1,5.2],left=0.07,right=0.99,top=0.86,bottom=0.2,wspace=0.13); a=fig.add_subplot(g[0]); c=fig.add_subplot(g[1]); w=0.138
def draw(axx,keys,xs,vals=False):
    for j,(k,lab,col,ht) in enumerate(ENC):
        P=np.array([b[d]["auroc"][k]["point"] for d in keys]); lo=np.array([b[d]["auroc"][k]["ci"][0] for d in keys]); hi=np.array([b[d]["auroc"][k]["ci"][1] for d in keys])
        xx=np.array(xs)+(j-2.5)*w; axx.bar(xx,P-0.5,bottom=0.5,width=w,color=col,edgecolor="black",lw=0.5,hatch=ht,label=lab); axx.errorbar(xx,P,yerr=[P-lo,hi-P],fmt="none",ecolor="black",elinewidth=0.6,capsize=1.3)
        if vals: axx.text(xx[0],hi[0]+0.004,f"{P[0]:.3f}",ha="center",va="bottom",fontsize=6.8,rotation=90)
plt.rcParams["hatch.linewidth"]=0.5
draw(a,["mean11"],[0],True); a.set_xticks([0]); a.set_xticklabels(["Mean of\n11 datasets"],fontsize=7.5); a.set_ylim(0.8,0.96); a.set_xlim(-0.55,0.55); a.set_ylabel("AUROC"); a.tick_params(axis="x",length=0)
draw(c,[d for d,_ in DS],range(11)); c.set_xticks(range(11)); c.set_xticklabels([d[1] for d in DS],fontsize=7); c.set_ylim(0.5,1.03); c.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0]); c.set_xlim(-0.6,10.6); c.tick_params(axis="x",length=0)
for x0,x1,t in ((0,3,"Diabetic retinopathy"),(4,6,"Glaucoma"),(7,9,"Multiple diseases"),(10,10,"Ultra-\nwidefield")):
    c.plot([x0-0.42,x1+0.42],[1.04,1.04],color="#555555",lw=0.8,clip_on=False); c.text((x0+x1)/2,1.048,t,ha="center",va="bottom",fontsize=7.5,color="#333333")
h,l=c.get_legend_handles_labels(); fig.legend(h,l,frameon=False,ncol=6,loc="lower center",bbox_to_anchor=(0.53,0.005),fontsize=6.9,columnspacing=0.9,handlelength=1.2,handletextpad=0.4)
fig.text(0.008,0.94,"A",fontweight="bold",fontsize=11); fig.text(0.215,0.94,"B",fontweight="bold",fontsize=11)
fig.savefig("Figure4.pdf",dpi=600); fig.savefig("Figure4.png",dpi=600); fig.savefig("Figure4_preview.jpg",dpi=130)
