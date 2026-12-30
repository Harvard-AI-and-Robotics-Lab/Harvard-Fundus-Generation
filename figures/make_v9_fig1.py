"""v9 Figure 1: v7 (minimal text) with small icons (fundus icons in colour) and the 22-cell state strip restored."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import numpy as np
import matplotlib, pandas as pd
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Polygon
from matplotlib import font_manager as fm
from PIL import Image
have={f.name for f in fm.fontManager.ttflist}
FONT=next((f for f in ("Arial","Helvetica","Liberation Sans","Nimbus Sans","DejaVu Sans") if f in have))
plt.rcParams.update({"font.family":FONT,"font.size":7.5,"pdf.fonttype":42,"hatch.linewidth":0.4})
G=WORK; K="black"; W,H=180,81
fig=plt.figure(figsize=(W/25.4,H/25.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
def box(x,y,w,h,fc="white"): ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=K,lw=0.7))
def arr(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=7,lw=0.8,color=K,shrinkA=0,shrinkB=0))
def line(xs,ys): ax.plot(xs,ys,color=K,lw=0.8,solid_capstyle="butt")
def head(x,y,s,**k): ax.text(x,y,s,fontweight="bold",fontsize=8.5,va="center",color=K,**k)
def body(x,y,s,**k):
    k.setdefault("fontsize",7.5); k.setdefault("va","center"); ax.text(x,y,s,linespacing=1.3,color=K,**k)

GR="#8A8A8A"
def fundus(x,y,r,fc="#DD7F3F"):
    ax.add_patch(Rectangle((x-r*1.12,y-r*1.12),r*2.24,r*2.24,fc="black",ec="none")); ax.add_patch(Circle((x,y),r,fc=fc,ec="none")); ax.add_patch(Circle((x+r*0.42,y),r*0.19,fc="#FFE7A8",ec="none")); t=np.linspace(0.1,1,20)
    for sg in (1,-1): ax.plot(x+r*0.42-t*r*1.15,y+sg*(t**0.7)*r*0.5,color="#8C2A12",lw=0.6); ax.plot(x+r*0.42-t*r*0.8,y+sg*(t**1.5)*r*0.78,color="#8C2A12",lw=0.45)
def note(x,y,w,h):
    ax.add_patch(Polygon([(x,y),(x+w,y),(x+w,y+h-1.6),(x+w-1.6,y+h),(x,y+h)],fc="white",ec=K,lw=0.7))
    for i in range(4): ax.plot([x+1,x+w-(1 if i%2 else 2)],[y+h-2.2-i*1.5]*2,color=GR,lw=0.7)
# ---------- A
ax.text(2,77.5,"A",fontsize=10,fontweight="bold",va="center"); head(7,77.5,"Development of the generator")
box(2,41,36,30); head(20,66.5,"Clinical archive",ha="center"); fundus(9.5,56.2,3.9); fundus(18.8,56.2,3.9,fc="#5E9A45"); note(25,51.7,6.5,9); body(20,45.8,"610,076 photographs\n64,592 patients",ha="center",fontsize=7)
ya,yb=65,47
line([38,41],[56,56]); line([41,41],[yb,ya]); arr(41,ya,45,ya); arr(41,yb,45,yb)
box(45,58,56,14); note(49,60.5,6.5,9); head(79,67.6,"Text prompt",ha="center"); body(79,62.3,"Findings, camera, eye, age, sex",ha="center",fontsize=7)
sty={1:dict(fc=K),0:dict(fc="white"),2:dict(fc="white",hatch="//////")}
box(45,40,56,14); head(73,50.7,"State of 22 findings",ha="center")
for i,v in enumerate([1,0,0,1,2,0,0,0,2,0,1,0,0,0,0,2,0,0,0,0,0,0]): ax.add_patch(Rectangle((48.8+i*2.2,45.6),2.2,2.2,ec=K,lw=0.45,**sty[v]))
for j,(s,l) in enumerate(((1,"Present"),(0,"Absent"),(2,"Unknown"))):
    ax.add_patch(Rectangle((52+j*15.5,41.7),1.8,1.8,ec=K,lw=0.45,**sty[s])); body(54.6+j*15.5,42.5,l,fontsize=6.5)
arr(101,ya,109,ya); arr(101,yb,109,yb)
box(109,40,30,32,fc="#EDEDED"); head(124,59.5,"HFG generator",ha="center"); body(124,52.5,"Fine-tuned\nStable Diffusion 3.5",ha="center")
arr(139,56,145,56)
head(161.5,72.3,"Synthetic data set",ha="center"); body(161.5,67.8,"300,000 photographs",ha="center")
S=pd.read_parquet(G+"downstream/clip_fc/syn300k.parquet").set_index("row")
for k,row in enumerate((147920,12062,283077,61537)):
    im=Image.open(G+"downstream/clip_fc/both_r64_256/"+S.loc[row].image_id.replace("/","_")).convert("RGB")
    x=146+(k%2)*16; y=52-(k//2)*13
    a=fig.add_axes([x/W,y/H,15/W,12/H]); a.imshow(im,aspect="auto"); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_linewidth(0.5)
# ---------- B
ax.text(2,32,"B",fontsize=10,fontweight="bold",va="center"); head(7,32,"Evaluation")
line([161.5,161.5],[39,28]); line([31,161.5],[28,28])
ev=[("Realism","FID, KID,\nprecision, recall"),("Finding fidelity","Classifiers for\n22 findings"),("Pretraining utility","Linear probing on\n11 public data sets")]
for i,(t,b) in enumerate(ev):
    x=3+i*59; box(x,3,56,19); arr(x+28,28,x+28,22); head(x+38,16.8,t,ha="center"); body(x+38,9.3,b,ha="center",fontsize=7)
fundus(8.5,12.5,3); ax.text(14.5,12.3,"≈",fontsize=10,ha="center",va="center",family="DejaVu Sans"); fundus(20.5,12.5,3,fc="#EBA36C")
fundus(73,12.8,4.2); ax.add_patch(Circle((71.6,11.6),1.7,fc="none",ec="white",lw=1.0)); ax.plot([72.9,75],[10.4,8.5],color="white",lw=1.4,solid_capstyle="round")
for i,(hh,c) in enumerate(((5,"#D9D9D9"),(4,"#7F8FA6"),(8,"#2F5D8A"))): ax.add_patch(Rectangle((127+i*3.4,8),2.8,hh*1.05,fc=c,ec=K,lw=0.5))
line([126,138],[8,8])
for e in ("pdf","png"): fig.savefig("Figure1."+e,dpi=600)
fig.savefig("Figure1_preview.jpg",dpi=130)
