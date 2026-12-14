"""Pooled out-of-fold US3M diagnostics for the three available imaging modes (BDE).

From the project root run
    python scripts/performance.py --scores work/results/cv_ensemble.csv --output work/figures
To use only aggregate curves and numerical summaries in this folder run
    python scripts/performance.py

Input CSV columns: outer, case, model, scenario, y, p. One seed-averaged
out-of-fold prediction per patient, method and input pattern is required.
Predictions and model cutoffs remain fixed. This code excludes patient
identifiers and individual score cutoffs from all exports.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import root, brentq
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = ["MatchedConcat", "Paired", "DualMean", "PairedColour"]
COLORS = ["#687D8E", "#178253", "#CA6B15", "#134D94"]
STYLES = [(0, (4.4, 1.5)), (0, (1.4, 1.2)), (0, (4.8, 1.4, 1.1, 1.4)), "-"]
MARKERS = ["s", "v", "^", "o"]
INK = "#182938"
LINE = "#A4B1BD"
GRID = "#E1E6EC"
REFERENCE = "#3A434D"
N_BOOT = 5000
SEED = 64412

def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")

def samples(folds):
    """Common patient resamples with the original outer test sizes."""
    rng=np.random.default_rng(SEED)
    out=np.ones((N_BOOT+1,len(folds)),np.int16)
    for fold in np.unique(folds):
        i=np.flatnonzero(folds==fold)
        out[1:,i]=rng.multinomial(len(i),np.full(len(i),1/len(i)),size=N_BOOT)
    assert (out.sum(axis=1)==len(folds)).all()
    return out

def diagnostics(y,p,weights):
    """Fixed prospective scores. Diagnostic logistic regressions only."""
    x=logit(p)
    zs=np.argsort(-p,kind="stable")
    edges=np.r_[0,np.flatnonzero(np.diff(p[zs]))+1]
    results=[]
    for start in range(0,len(weights),384):
        w=weights[start:start+384].astype(float)
        n=w.sum(1)
        pos=np.add.reduceat((w*y)[:,zs],edges,axis=1)
        neg=np.add.reduceat((w*(1-y))[:,zs],edges,axis=1)
        a,b=pos.sum(1),neg.sum(1)
        assert np.all(a*b>0)
        cp,cn=np.cumsum(pos,axis=1),np.cumsum(neg,axis=1)
        auc=(neg*(cp-pos*.5)).sum(1)/(a*b)
        ap=(pos*cp/np.maximum(cp+cn,1)).sum(1)/a
        brier=(w*(p-y)**2).sum(1)/n
        frac_y=(w*y).sum(1)/n
        mean_p=(w*p).sum(1)/n
        alpha=np.zeros(len(w));beta=np.ones(len(w));off=np.zeros(len(w))
        for step in range(40):
            z=expit(alpha[:,None]+beta[:,None]*x)
            v=w*z*(1-z);u=w*(y-z)
            a11=v.sum(1);a12=(v*x).sum(1);a22=(v*x*x).sum(1)
            b1=u.sum(1);b2=(u*x).sum(1)
            det=a11*a22-a12*a12
            assert np.all(det>0)
            delta0=(a22*b1-a12*b2)/det;delta1=(a11*b2-a12*b1)/det
            alpha+=delta0;beta+=delta1
            z0=expit(off[:,None]+x)
            dc=(w*(y-z0)).sum(1)/(w*z0*(1-z0)).sum(1)
            off+=dc
            if np.max(np.abs([delta0,delta1,dc]))<1e-10:break
        else:raise ValueError("Calibration diagnostic did not converge.")
        results.append(np.column_stack([auc,ap,brier,frac_y,mean_p,alpha,beta,off]))
    results=np.vstack(results)
    X=np.c_[np.ones_like(x),x]
    fit=root(lambda v:X.T@(expit(X@v)-y),[0.,1.])
    assert fit.success
    citl=brentq(lambda v:np.mean(expit(x+v))-y.mean(),-99.,99.)
    np.testing.assert_allclose(results[0],[roc_auc_score(y,p),average_precision_score(y,p),
        np.mean((p-y)**2),y.mean(),p.mean(),*fit.x,citl],rtol=0,atol=1e-9)
    return {key:(col[0],*np.quantile(col[1:],[.025,.975])) for key,col in zip(
        ["auroc","average_precision","brier","prevalence","mean_prediction",
         "calibration_intercept_joint","calibration_slope_joint","calibration_in_the_large"],results.T)}

def calculate(path):
    q=read_csv(path)
    q=q[q.scenario.eq("BDE")&q.model.isin(METHODS)].copy()
    assert not q.duplicated(["model","case"]).any()
    if "patient" in q:
        assert q.patient.nunique()==q.case.nunique()
        assert q.groupby("patient").case.nunique().eq(1).all()
    assert q.groupby("case")[["y","outer"]].nunique().eq(1).all().all()
    q=q.sort_values(["outer","case"])
    base=q[q.model==METHODS[0]]
    assert len(base)==246 and base.y.sum()==103 and base.outer.nunique()==5
    y=base.y.to_numpy(dtype=int)
    assert set(y)=={0,1}
    w=samples(base.outer.to_numpy())
    data=[];results=[]
    def add(m,panel,x,z,counts=None):
        for i,(a,b) in enumerate(zip(x,z)):
            data.append([m,panel,i+1,a,b,counts[i] if counts is not None else np.nan])
    t=np.arange(10,101)/200.
    pi=y.mean()
    for m in METHODS:
        g=q[q.model==m]
        assert list(g.case)==list(base.case)
        p=g.p.to_numpy(dtype=float)
        assert np.all((0<p)&(p<1))
        estim=diagnostics(y,p,w)
        for key,row in estim.items():results.append([m,key,*row])
        fpr,tpr,_=roc_curve(y,p,drop_intermediate=True)
        add(m,"ROC",fpr,tpr)
        precision,recall,_=precision_recall_curve(y,p)
        add(m,"PR",recall,precision)
        parts=np.array_split(np.argsort(p,kind="stable"),6)
        assert all(len(i)==41 for i in parts)
        assert all(p[a].max()<p[b].min() for a,b in zip(parts,parts[1:]))
        add(m,"reliability",[p[i].mean() for i in parts],[y[i].mean() for i in parts],[len(i) for i in parts])
        predicted=p[None,:]>=t[:,None]
        net=(y*predicted).mean(1)-((1-y)*predicted).mean(1)*t/(1-t)
        add(m,"DCA",t,net)
    add("Flag all","DCA",t,pi-(1-pi)*t/(1-t))
    add("Flag none","DCA",t,np.zeros_like(t))
    add("Chance","ROC",[0,1],[0,1])
    add("Prevalence","PR",[0,1],[pi,pi])
    add("Perfect calibration","reliability",[0,1],[0,1])
    points=pd.DataFrame(data,columns=["model","panel","point","x","y","group_n"])
    metrics=pd.DataFrame(results,columns=["model","metric","estimate","lo","hi"])
    return points,metrics

def draw(points,metrics,path):
    mpl.rcParams.update({
        "figure.facecolor":"white","savefig.facecolor":"white",
        "font.family":"DejaVu Sans","font.size":8.3,"pdf.fonttype":42,
        "axes.edgecolor":LINE,"axes.linewidth":.5,"axes.labelcolor":INK,
        "text.color":INK,"xtick.color":INK,"ytick.color":INK,
        "xtick.labelsize":7.4,"ytick.labelsize":7.4,
        "xtick.major.width":.46,"ytick.major.width":.46,
        "xtick.major.size":2.0,"ytick.major.size":2.0,
        "axes.axisbelow":True,"legend.frameon":False,
        "axes.unicode_minus":True,"axes.labelsize":8.6,
        "axes.labelpad":3.7,
    })
    fig=plt.figure(figsize=(6.22,5.10))
    key=fig.add_axes([.01,.936,.98,.065]);key.axis("off")
    handles=[Line2D([0],[0],marker=mk,color=c,ls=ls,lw=1.14,ms=4.8,label=k)
             for k,c,ls,mk in zip(METHODS,COLORS,STYLES,MARKERS)]
    key.legend(handles=handles,loc="center",ncol=4,fontsize=8.5,columnspacing=1.22,handletextpad=.38)
    names=["ROC","PR","reliability","DCA"]
    xlabels=["False positive rate","Recall","Mean predicted probability","Threshold probability"]
    ylabels=["Sensitivity","Precision","Observed malignant fraction","Net benefit"]
    diag=metrics.pivot(index="model",columns="metric",values="estimate").loc[METHODS]
    for k,name in enumerate(names):
        row,col=divmod(k,2)
        ax=fig.add_axes([.104+.495*col,.577-.473*row,.377,.346])
        ax.set_xlabel(xlabels[k]);ax.set_ylabel(ylabels[k])
        ax.grid(True,color=GRID,lw=.46)
        ax.tick_params(pad=2.4)
        section=points[points.panel==name]
        for label,g in section[~section.model.isin(METHODS)].groupby("model"):
            ax.plot(g.x,g.y,color=REFERENCE,ls=":" if label=="Flag none" else "--",lw=.9,zorder=1.3)
        for j,m in enumerate(METHODS):
            sub=section[section.model==m]
            opt={"ls":STYLES[j],"lw":1.12 if j==3 else .94,
                 "color":COLORS[j],"zorder":2+j*.1}
            if name=="ROC":
                ax.plot(sub.x,sub.y,**opt)
            elif name=="PR":
                ax.step(sub.x,sub.y,where="post",**opt)
            elif name=="reliability":
                ax.plot(sub.x,sub.y,marker=MARKERS[j],ms=4.3,mec="white",mew=.42,**opt)
            else:ax.plot(sub.x,sub.y,**opt)
        if k<3:ax.set(xlim=(-.02,1.02),xticks=np.arange(6)/5)
        if k in [0,2]:ax.set(ylim=(-.02,1.02),yticks=np.arange(6)/5)
        if k==1:ax.set(ylim=(.35,1.015),yticks=np.arange(4,11)/10.)
        if k==3:ax.set(xlim=(.05,.5),xticks=[.05,.1,.2,.3,.4,.5],ylim=(-.195,.425),yticks=np.arange(-1,5)/10.)
        if k in [0,1]:
            hdr="AUROC" if k==0 else "AP"
            metric="auroc" if k==0 else "average_precision"
            x=.736 if k==0 else .123;y=.432 if k==0 else .543
            ax.add_patch(mpl.patches.Rectangle((x-.02,y-.382),.284,.438,transform=ax.transAxes,facecolor="white",edgecolor="none",alpha=.94,zorder=2.9))
            ax.text(x+.108,y,hdr,ha="center",va="center",transform=ax.transAxes,
                    fontsize=8.0,color=INK,weight="bold")
            for j,m in enumerate(METHODS):
                a=y-(j+1)*.082
                ax.plot(x+.012,a,color=COLORS[j],marker=MARKERS[j],markersize=4.0,
                        transform=ax.transAxes,clip_on=False,zorder=4)
                ax.text(x+.05,a,f"{diag.loc[m,metric]:.4f}",ha="left",va="center",color=INK,
                        transform=ax.transAxes,fontsize=7.45)
        if k==3:
            ax.text(.36,.605,"Flag all",color=REFERENCE,transform=ax.transAxes,
                    fontsize=7.5,ha="left",va="center",rotation=-28)
            ax.text(.13,.232,"Flag none",color=REFERENCE,transform=ax.transAxes,
                    fontsize=7.5,ha="left",va="center")
        loc=(.285,.016)
        ax.text(*loc,f"({'abcd'[k]})",ha="left",va="bottom",transform=ax.transAxes,fontsize=8.6,
                weight="bold",color=INK,bbox=dict(facecolor="white",edgecolor="none",pad=.4))
    fig.savefig(path/"performance.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(path/"performance.png",dpi=600)
    plt.close(fig)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--scores",type=Path)
    cli.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.scores:
        pts,met=calculate(args.scores)
        pts.to_csv(args.output/"performance.csv",index=False)
        met.to_csv(args.output/"performance_metrics.csv",index=False)
    else:
        rootdir=Path(__file__).resolve().parent
        pts=read_csv(rootdir/"performance.csv")
        met=read_csv(rootdir/"performance_metrics.csv")
    draw(pts,met,args.output)
