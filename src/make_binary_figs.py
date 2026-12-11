import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT="final_outputs/"
conf=json.load(open(OUT+"binary_numbers.json"))["confusion_binary_gradboost"]
fig,ax=plt.subplots(1,3,figsize=(9,3))
for a,(s,c) in zip(ax,conf.items()):
    c=np.array(c); r=c/c.sum(1,keepdims=True)
    a.imshow(r,vmin=0,vmax=1,cmap="viridis")
    for i in range(2):
        for j in range(2):
            a.text(j,i,f"{r[i,j]:.2f}\n({c[i,j]})",ha="center",va="center",color="w" if r[i,j]<.6 else "k",fontsize=9)
    a.set_xticks([0,1]);a.set_yticks([0,1]);a.set_xticklabels(["Dropout","Not dropout"],fontsize=8);a.set_yticklabels(["Dropout","Not dropout"],fontsize=8)
    a.set_title(s+" (binary GradBoost)",fontsize=9);a.set_xlabel("Predicted",fontsize=8)
ax[0].set_ylabel("True",fontsize=8)
plt.tight_layout();plt.savefig(OUT+"binary_confusion.png",dpi=200);plt.close()

d=pd.read_csv(OUT+"binary_results.csv")
b=d[d.model=="GradBoost"];c=d[d.model.str.contains("collapsed")]
fig,ax=plt.subplots(1,3,figsize=(9,3.3),sharey=True)
x=np.arange(3);w=.38
for a,(col,t) in zip(ax,[("dropout_recall","Dropout recall"),("dropout_precision","Dropout precision"),("dropout_f1","Dropout F1")]):
    a.bar(x-w/2,c[col].values,w,label="3-class (collapsed)");a.bar(x+w/2,b[col].values,w,label="Binary")
    a.set_xticks(x);a.set_xticklabels(["Stage 1","Stage 2","Stage 3"],fontsize=8);a.set_title(t,fontsize=9);a.set_ylim(0,1)
ax[0].legend(fontsize=7,loc="upper left",bbox_to_anchor=(0,-0.12),ncol=2,frameon=False)
plt.tight_layout();plt.savefig(OUT+"binary_comparison.png",dpi=200)
