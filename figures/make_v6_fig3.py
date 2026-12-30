"""v5 Figure 3. (A) realism metrics by camera type of the test record for SD 3.5, RetinaLogos, SynFundus-1M (conventional only) and HFG
(eval/ext_baselines/realism_split.json); (B) finding-classifier AUROC, unchanged from v3."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from hfg_paths import REPO, WORK
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,REPO + "lib"); from common_names import NM
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":0.7,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"hatch.linewidth":0.5})
G=WORK; OR,LG="#D55E00","#D9D9D9"
R=json.load(open(G+"eval/ext_baselines/realism_split.json"))
M=[("sd35","SD 3.5",dict(color=LG)),("retinalogos","RetinaLogos",dict(color="#8C8C8C")),("synfundus","SynFundus-1M",dict(color="white",hatch="////")),("medfusion","Medfusion",dict(color="white",hatch="....")),("hfg_test","HFG",dict(color=OR))]
GR=[("conventional","Conventional"),("ultra_widefield","UWF")]
fig=plt.figure(figsize=(180/25.4,178/25.4)); ga=fig.add_gridspec(1,4,left=0.065,right=0.985,top=0.925,bottom=0.70,wspace=0.42); gb=fig.add_gridspec(1,1,left=0.30,right=0.80,top=0.575,bottom=0.055)
for i,(lab,key,sc) in enumerate([("FID ↓","fid",1),("KID × 1,000 ↓","kid",1000),("Precision ↑","precision",1),("Recall ↑","recall",1)]):
    a=fig.add_subplot(ga[0,i]); top=0; hs=[]
    for g,(gk,gl) in enumerate(GR):
        ms=[m for m in M if not (m[0] in ("synfundus","medfusion") and gk!="conventional")]; w=0.17
        for j,(mk,ml,st) in enumerate(ms):
            v=R[f"{mk}|{gk}"][key]*sc; x=g+(j-(len(ms)-1)/2)*w; h=a.bar(x,v,width=w*0.92,edgecolor="black",lw=0.5,**st); top=max(top,v)
            a.text(x,v,(f"{v:.0f}" if sc*v>=10 and key in("fid","kid") else f"{v:.2f}"),ha="center",va="bottom",fontsize=5,rotation=90 if key in("precision","recall") else 0)
            if g==0: hs.append((h,ml))
    a.set_xticks([0,1]); a.set_xticklabels([l for _,l in GR],fontsize=7); a.set_title(lab,fontsize=9); a.set_ylim(0,top*1.2); a.set_xlim(-0.55,1.5); a.tick_params(axis="x",length=0)
    if i==0: fig.legend([h for h,_ in hs],[l for _,l in hs],frameon=False,loc="upper center",bbox_to_anchor=(0.53,0.995),ncol=5,fontsize=7.5,handlelength=1.3,columnspacing=1.6)
b=json.load(open(G+"downstream/clip_fc/filt2/score.json")); F=b["findings"]
c=fig.add_subplot(gb[0,0]); order=sorted(F,key=lambda f:F[f]["syn_auc"]); y=np.arange(len(order))
c.barh(y,[F[f]["syn_auc"]-0.5 for f in order],left=0.5,height=0.62,color=OR,edgecolor="black",lw=0.4,label="HFG synthetic photographs")
c.scatter([F[f]["real_auc"] for f in order],y,marker="|",s=70,color="black",lw=1.6,zorder=3,label="Real photographs (reference)")
c.axvline(0.5,color="black",lw=0.7); c.set_yticks(y); c.set_yticklabels([NM[f] for f in order]); c.set_ylim(-0.7,len(order)-0.3); c.set_xlim(0.45,1.0); c.set_xticks([0.5,0.6,0.7,0.8,0.9,1.0]); c.set_xlabel("AUROC of the finding classifier (0.5 = chance)")
c.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.35,1.0),ncol=2,fontsize=8,columnspacing=1.2,handlelength=1.2); c.tick_params(axis="y",length=0)
fig.text(0.008,0.975,"A",fontweight="bold",fontsize=11); fig.text(0.008,0.615,"B",fontweight="bold",fontsize=11)
fig.savefig("Figure3.pdf",dpi=600); fig.savefig("Figure3.png",dpi=600); fig.savefig("Figure3_preview.jpg",dpi=110)
