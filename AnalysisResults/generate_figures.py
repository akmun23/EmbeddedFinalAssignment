#!/usr/bin/env python3
"""Generate publication-ready figures from the tracked report measurements."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
NETWORKS=("GeoCNN","Direct CNN","SNN")
MODES=("unfiltered","FIR","IIR")
COLORS=("#52769b","#d68a3a","#489780")

def main(output):
    output.mkdir(parents=True,exist_ok=True)
    scores=json.loads((HERE/"classification/summary.json").read_text())
    hw=json.loads((HERE/"hardware/summary.json").read_text())
    cfg=json.loads((HERE/"dataset/release_provenance.json").read_text())
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
    def save(fig,name):
        fig.tight_layout()
        for ext in ("svg","png"):fig.savefig(output/f"{name}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8))
    x=np.arange(3)
    for j,m in enumerate(MODES):
        y=[100*scores["networks"][n]["by_mode"][m]["accuracy"] for n in NETWORKS]
        bars=ax.bar(x+(j-1)*.24,y,.23,label=("Raw","FIR","IIR")[j],color=COLORS[j])
        ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=NETWORKS,ylabel="Accuracy (%)",ylim=(0,110))
    ax.legend(ncol=3,loc="lower center");save(fig,"classification_accuracy")
    fig,axs=plt.subplots(3,3,figsize=(10,9),layout="constrained")
    classes=scores["classes"]
    for i,n in enumerate(NETWORKS):
        for j,m in enumerate(MODES):
            ax=axs[i,j];cm=np.array(scores["networks"][n]["by_mode"][m]["confusion_matrix"])
            ax.imshow(cm,cmap="Blues",vmin=0,vmax=100)
            for a,b in np.ndindex(cm.shape):
                ax.text(b,a,str(cm[a,b]),ha="center",va="center",fontsize=8,color="white" if cm[a,b]>55 else "#222")
            ax.set(xticks=range(5),yticks=range(5),xticklabels=classes,yticklabels=classes)
            ax.tick_params(axis="x",rotation=40,labelsize=7);ax.tick_params(axis="y",labelsize=7)
            ax.set_title(f"{n} ({('Raw','FIR','IIR')[j]})",fontsize=10)
            ax.set_xlabel("Predicted");ax.set_ylabel("True")
    for ext in ("svg","png"):fig.savefig(output/f"confusion_matrices.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)
    hls=hw["hls"]
    fig,ax=plt.subplots(figsize=(7,3.8))
    b=ax.bar(list(hls),[v["max_latency_us"] for v in hls.values()],color="#52769b")
    ax.bar_label(b,fmt="%.1f",padding=3);ax.set_ylabel("Maximum HLS latency (µs)")
    ax.tick_params(axis="x",rotation=15);ax.set_ylim(0,700);save(fig,"hls_latency")
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for ax,key,title in zip(axs.ravel(),("lut","ff","bram18k","dsp"),("LUTs","Flip-flops","BRAM18K","DSPs")):
        b=ax.bar(list(hls),[v[key] for v in hls.values()],color="#52769b")
        ax.bar_label(b,fontsize=8,padding=2);ax.set_title(title);ax.tick_params(axis="x",rotation=20,labelsize=8);ax.margins(y=.15)
    save(fig,"hls_resources")
    fig,ax=plt.subplots(figsize=(7,3.8))
    for j,key in enumerate(("wns_ns","whs_ns")):
        b=ax.bar(x+(j-.5)*.32,[hw["implementation"][n][key] for n in NETWORKS],.3,label=("Setup WNS","Hold WHS")[j],color=COLORS[j])
        ax.bar_label(b,fmt="%.3f",padding=3)
    ax.axhline(0,color="black",linewidth=.7);ax.set(xticks=x,xticklabels=NETWORKS,ylabel="Post-route slack (ns)",ylim=(0,.075))
    ax.legend();save(fig,"routed_timing")
    fig,ax=plt.subplots(figsize=(5.5,3.5));counts=cfg["training_mixture"]["counts"]
    b=ax.bar(["Original","Augmented","Synthetic"],[counts[k] for k in "OAS"],color=COLORS);ax.bar_label(b,padding=3)
    ax.set_ylabel("Training recordings");ax.margins(y=.15);save(fig,"dataset_composition")
    with (HERE/"dataset/selection_experiments.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["study"]=="ratio_all"]
    groups={}
    for r in rows:
        key="/".join(r["batch_"+k] for k in "OAS")
        groups.setdefault(key,[]).append(100*int(r["correct"])/int(r["n"]))
    labels=list(groups);mean=[np.mean(groups[k]) for k in labels];std=[np.std(groups[k],ddof=1) for k in labels]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(labels,mean,yerr=std,capsize=3,color=["#489780" if k=="16/64/16" else "#52769b" for k in labels])
    ax.set(xlabel="Batch quotas O / A / S (96 samples)",ylabel="Development accuracy (%)",title="Historical dataset-ratio selection (six seeds)",ylim=(0,105))
    ax.tick_params(axis="x",rotation=25);save(fig,"dataset_ratio_selection")
    print("Generated seven figures (SVG and PNG) in",output)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE.parent/".build/report_figures")
    main(p.parse_args().output)
