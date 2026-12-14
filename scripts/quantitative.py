"""Generate four PairedColour figures directly from the nested US3M comparison.

Usage
    python scripts/quantitative.py --source results --output work/figures
    python scripts/quantitative.py --source . --output rerender

The first invocation reads cv_folds.csv, cv_summary.csv and cv_contrasts.csv.
The second invocation uses the four compact CSV extracts in the source folder.
Data and source code use the original model identifiers. This script makes no
changes to the operating thresholds, masks, participants, or bootstrap results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

WIDTH = 5.34
MODES = ["B","D","E","BD","BE","DE","BDE"]
METHODS = ["MatchedConcat","Paired","DualMean","PairedRGB","PairedIntensity","PairedColour"]
KEY = ["MatchedConcat","DualMean","PairedColour"]
FOLDS = [f"fold{j}" for j in range(1,6)]
METRICS = ["auc","brier"]
METRIC_NAMES = ["AUROC", "Brier score"]
INK = "#182938"
LINE = "#A4B1BD"
GRID = "#DCE3E9"
BLUE = "#246097"
RED = "#B53825"
ORANGE = "#B36422"
GREY = "#627887"

def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")

def tables(source):
    """Load a complete experiment or the compact extract and check consistency."""
    if not (source/"cv_folds.csv").is_file():
        return {name:read_csv(source/f"{name}.csv")
                for name in ("subsets","stability","contrasts","decisions")}
    f=read_csv(source/"cv_folds.csv")
    s=read_csv(source/"cv_summary.csv")
    c=read_csv(source/"cv_contrasts.csv")
    assert not f.duplicated(["model","scenario","outer"]).any()
    assert not s.duplicated(["model","scenario","metric"]).any()
    assert not c.duplicated(["model","ref_model","scenario","metric"]).any()
    ss=s[s.model.isin(METHODS)&s.scenario.isin(MODES+["all7"])&s.metric.isin(METRICS)].copy()
    assert len(ss)==len(METHODS)*(len(MODES)+1)*2
    for row in ss.itertuples():
        t=f[(f.model==row.model)&f.scenario.isin(MODES if row.scenario=="all7" else [row.scenario])]
        v=t.groupby("outer")[row.metric].mean().sort_index().to_numpy()
        np.testing.assert_allclose(v,[getattr(row,n) for n in FOLDS],rtol=0,atol=1e-13)
        np.testing.assert_allclose(v.mean(),row.mean,rtol=0,atol=1e-13)
    subs=ss[["model","scenario","metric","mean"]].copy()
    stability=ss[ss.model.isin(KEY)&ss.scenario.isin(["BDE","all7"])].copy()
    con=c[(c.model=="PairedColour")&c.ref_model.isin(METHODS[:-1])&
          c.scenario.isin(["all7","BDE"])&c.metric.isin(METRICS)].copy()
    assert len(con)==20
    for row in con.itertuples():
        t=ss[(ss.scenario==row.scenario)&(ss.metric==row.metric)].set_index("model")
        np.testing.assert_allclose(row.delta, t.loc["PairedColour","mean"]-t.loc[row.ref_model,"mean"],
                                   rtol=0,atol=1e-13)
        np.testing.assert_allclose([getattr(row,n) for n in FOLDS],
                                   t.loc["PairedColour",FOLDS].values.astype(float)
                                   -t.loc[row.ref_model,FOLDS].values.astype(float),
                                   rtol=0,atol=1e-13)
    counts=f[(f.model=="PairedColour")&f.scenario.isin(MODES)]
    assert len(counts)==35
    counts=counts.groupby("scenario")[["tp","fn","tn","fp"]].sum().loc[MODES].reset_index()
    assert (counts.tp+counts.fn==103).all() and (counts.tn+counts.fp==143).all()
    return {"subsets":subs,"stability":stability,"contrasts":con,"decisions":counts}

def save(fig,path):
    fig.savefig(path.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(path.with_suffix(".png"),dpi=600)
    plt.close(fig)

def style():
    mpl.rcParams.update({
        "figure.facecolor":"white","savefig.facecolor":"white",
        "font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
        "axes.edgecolor":LINE,"axes.linewidth":.52,"axes.labelcolor":INK,
        "text.color":INK,"xtick.color":INK,"ytick.color":INK,
        "xtick.labelsize":7.3,"ytick.labelsize":7.3,
        "xtick.major.width":.48,"ytick.major.width":.48,
        "xtick.major.size":2.0,"ytick.major.size":2.0,
        "axes.axisbelow":True,"legend.frameon":False,
        "axes.unicode_minus":True,"axes.labelsize":8.25,
        "svg.fonttype":"none","axes.labelpad":3,
    })

def subsets(s,path):
    fig=plt.figure(figsize=(WIDTH,3.31))
    ax=fig.add_axes([.005,.013,.99,.974]);ax.axis("off")
    ax.set_xlim(-1.98,8.135);ax.set_ylim(14.52,-.03)
    posx=np.array([0,1,2,3.045,4.045,5.045,6.090,7.135])
    ramps=[["#F0F8FC","#C4E2F4","#A7D5F0","#76BADF","#4496CA"],
           ["#FFF5EF","#FFDDC6","#FFB892","#F6936E","#E26751"]]
    normalizers=[Normalize(.710,.950),Normalize(.100,.220)]
    for k,(m,metric) in enumerate(zip(METRICS,METRIC_NAMES)):
        top=k*7.46
        a=s[s.metric==m].pivot(index="model",columns="scenario",values="mean").loc[METHODS,MODES+["all7"]]
        cmap=LinearSegmentedColormap.from_list(m,ramps[k],N=512)
        ax.text(-1.94,top+.45,f"({'ab'[k]}) {metric}",fontsize=8.35,weight="bold",va="center")
        for xx,lab in zip(posx,MODES+["Mean"]):
            ax.text(xx+.5,top+.45,lab,ha="center",va="center",fontsize=7.85,weight="bold")
        ax.plot([-1.96,8.135],[top+.89]*2,c=LINE,lw=.45)
        for i,method in enumerate(METHODS):
            yy=top+.95+i
            ax.text(-1.94,yy+.5,method,ha="left",va="center",fontsize=7.75,
                    weight="bold" if i==len(METHODS)-1 else "normal")
            for j,xx in enumerate(posx):
                v=a.iloc[i,j];c=cmap(normalizers[k](v))
                ax.add_patch(Rectangle((xx,yy),1,1,facecolor=c,edgecolor="white",lw=.75))
                ax.text(xx+.5,yy+.5,f"{v:.4f}",ha="center",va="center",
                        color="#101A24",
                        fontsize=7.7,weight="bold" if j==7 else "normal")
    save(fig,path)

def stability(s,path):
    fig=plt.figure(figsize=(WIDTH,3.74))
    # One common key. The horizontal offsets separate methods with similar fold estimates.
    x=np.arange(1,6)
    styles=[(GREY,"s"),(ORANGE,"^"),(BLUE,"o")]
    key=fig.add_axes([.005,.923,.99,.074]);key.axis("off")
    handles=[Line2D([0],[0],marker=p,color=c,lw=.98,ms=5.0,label=k) for k,(c,p) in zip(KEY,styles)]
    key.legend(handles=handles,loc="center",ncol=3,fontsize=8.2,columnspacing=2,handletextpad=.47)
    for row,metric in enumerate(METRICS):
        for col,scen in enumerate(["BDE","all7"]):
            ax=fig.add_axes([.12+.455*col,.565-.455*row,.41,.35])
            ax.set(xlim=(.57,5.43),xticks=x)
            ax.grid(visible=True,axis="y",lw=.48,c=GRID)
            if row==0:
                ax.set(ylim=(.722,.997),yticks=[.75,.80,.85,.90,.95])
            else:
                ax.set(ylim=(.054,.251),yticks=[.06,.10,.14,.18,.22])
            ax.tick_params(axis="both",pad=2)
            ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
            if col==0:ax.set_ylabel(METRIC_NAMES[row])
            else:ax.tick_params(labelleft=False,left=False)
            if row==1:ax.set_xlabel("Outer fold")
            tag=f"({'abcd'[row*2+col]})  "+("BDE" if col==0 else "Seven-subset mean")
            ax.text(.04,.885 if row==1 else .045,tag,ha="left",va="bottom",transform=ax.transAxes,fontsize=7.7,
                    weight="bold",color=INK,bbox=dict(facecolor='white',edgecolor='none',pad=.75))
            for j,(method,(c,p)) in enumerate(zip(KEY,styles)):
                y=s[(s.model==method)&(s.metric==metric)&(s.scenario==scen)].iloc[0][FOLDS].to_numpy(float)
                xx=x+(j-1)*.163
                ax.plot(xx,y,lw=.94,c=c,ls=["--","-.", "-"][j],alpha=.95,clip_on=False)
                ax.scatter(xx,y,marker=p,c=c,edgecolor="white",lw=.42,s=20.5,zorder=3)
    save(fig,path)

def contrasts(c,path):
    fig=plt.figure(figsize=(WIDTH,2.69))
    key=fig.add_axes([.008,.885,.984,.108]);key.axis("off")
    hands=[Line2D([0],[0],marker=p,color=h,lw=1,ms=5,label=k) for h,p,k in
           [(BLUE,"o","BDE"),(RED,"D","Seven-subset mean")]]
    key.legend(handles=hands,loc="center",ncol=2,columnspacing=2,fontsize=8,handletextpad=.5)
    for k,m in enumerate(METRICS):
        ax=fig.add_axes([.209+.413*k,.182,.372,.696])
        for i in range(0,5,2):ax.axhspan(i-.50,i+.50,facecolor="#F2F5F7")
        ax.axvline(0,color="#526169",lw=.8,ls=(0,(3,2)),zorder=1)
        ax.set_yticks(np.arange(5),METHODS[:-1]);ax.set_ylim(4.53,-.53)
        if k==0:
            ax.set(xlim=(-.013,.073),xticks=[0,.02,.04,.06])
            ax.set_xlabel("(a)  AUROC difference",fontsize=8.1)
        else:
            ax.set(xlim=(-.042,.006),xticks=[-.04,-.03,-.02,-.01,0])
            ax.set_xlabel("(b)  Brier score difference",fontsize=8.1)
            ax.tick_params(labelleft=False)
        ax.tick_params(axis="y",length=0,labelsize=7.45)
        ax.tick_params(axis="x",labelsize=7.1,pad=2.4)
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
        for off,scenario,col,mark in [(-.163,"BDE",BLUE,"o"),(.163,"all7",RED,"D")]:
            q=c[(c.metric==m)&(c.scenario==scenario)].set_index("ref_model").loc[METHODS[:-1]]
            ax.errorbar(q.delta,np.arange(5)+off,xerr=np.vstack([q.delta-q.delta_lo,q.delta_hi-q.delta]),
                        fmt=mark,color=col,ecolor=col,elinewidth=1.05,capthick=.75,capsize=2.05,
                        markeredgecolor=col,markeredgewidth=.62,ms=3.7,zorder=3)
    save(fig,path)

def decisions(d,path):
    fig=plt.figure(figsize=(WIDTH,2.83))
    for k,(a,b,n,label) in enumerate([("tp","fn",103,"Malignant"),("tn","fp",143,"Benign")]):
        ax=fig.add_axes([.077+k*.470,.166,.426,.812])
        ax.set_xlim(0,n);ax.set_ylim(6.66,-1.9)
        ax.set_yticks(np.arange(7),MODES)
        ax.set_xticks(np.linspace(0,n,5),["0","25","50","75","100"])
        ax.set_xlabel("Patients (%)")
        ax.tick_params(axis="y",pad=3,length=0,labelsize=7.9)
        if k==1:ax.tick_params(labelleft=False)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.text(.5,.975,f"({'ab'[k]})  {label} (n = {n})",va="top",ha="center",weight="bold",
                fontsize=8.1,transform=ax.transAxes)
        for xx,fc,key in [(.292,BLUE,a.upper()),(.572,"#FFBB91",b.upper())]:
            ax.add_patch(Rectangle((xx,.866),.064,.047,transform=ax.transAxes,facecolor=fc,edgecolor="none"))
            ax.text(xx+.079,.887,key,va="center",fontsize=7.65,transform=ax.transAxes)
        z=d.set_index("scenario").loc[MODES]
        for j,(good,bad) in enumerate(zip(z[a],z[b])):
            ax.barh(j,good,height=.75,color=BLUE,linewidth=0)
            ax.barh(j,bad,height=.75,left=good,color="#FFBB91",linewidth=0)
            ax.text(good/2,j,str(good),va="center",ha="center",fontsize=7.75,color="white",weight="bold")
            ax.text(good+bad/2,j,str(bad),va="center",ha="center",fontsize=7.75,color="#321810",weight="bold")
    save(fig,path)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    style()
    tab=tables(args.source)
    for fn in (subsets,stability,contrasts,decisions):
        path=args.output/fn.__name__
        df=tab[fn.__name__]
        df.to_csv(path.with_suffix(".csv"),index=False)
        fn(df,path)
