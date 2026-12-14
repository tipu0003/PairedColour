"""Local signed activation panels. Requires an authorized dataset, never uploaded."""
import argparse
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import zoom
from . import OUTPUT, CACHE, SEEDS, MODES
matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#74848c','xtick.color':'#233547','ytick.color':'#233547','axes.labelcolor':'#233547'})

def selected(scores):
    s=scores[scores.model=='PairedColour']
    p=s.pivot(index='case',columns='scenario',values='p')
    a=s[s.scenario=='BDE'].set_index('case').join(p)
    a['correct']=(a.p>=a.threshold)==a.y
    a['hash']=[sha256(('PC-US3M-'+z).encode()).hexdigest() for z in a.index]
    keys=[]
    for y,good in [(0,True),(1,True),(0,False),(1,False)]:
        t=a[(a.y==y)&(a.correct==good)]
        if t.empty:raise ValueError("A diagnostic stratum is empty")
        keys.append(t.assign(dist=abs(t.p-t.p.median())).sort_values(['dist','hash']).index[0])
    single=s[s.scenario=='B'].set_index('case')
    isok=(single.p>=single.threshold)==single.y
    for op in [1,0]:
        keep=(a.correct&~isok) if op else (~a.correct&isok)
        q=a[keep&~a.index.isin(keys)].copy()
        v=q.p-q.B
        keys.append(q.assign(dist=abs(v-v.median())).sort_values(['dist','hash']).index[0])
    return a.loc[keys].copy()

def prepare(out):
    import torch,cv2
    from .network import Paired,Bags,chunks
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    g=pd.read_csv(CACHE/'manifest.csv')
    scores=pd.read_csv(OUTPUT/'cv_ensemble.csv',float_precision='round_trip')
    c=selected(scores)
    bags=Bags()
    heat=np.zeros((len(g),8,8));count=np.zeros(len(g))
    weights=[];kernels=[]
    for j in range(5):
        pool=pd.concat([pd.read_csv(CACHE/f'outer{j}_{k}.csv') for k in range(5)]).pivot(index='case',columns='scenario',values='raw')
        y=g.drop_duplicates('case').set_index('case').loc[pool.index].y
        for mask in MODES:
            score=((expit(pool[list(mask)]).subtract(y,axis='index'))**2).mean()
            r=np.exp(-10*score);r=.75*r/r.sum()+.25/len(r)
            for m in mask:kernels.append([j,mask,m,score[m],r[m]])
        ids=pd.read_csv(OUTPUT/'rotations.csv')
        ids=ids.loc[(ids.outer==j)&(ids.subset=='test'),'case'].to_numpy()
        for k in range(5,10):
            saved=pd.read_csv(CACHE/f'outer{j}_{k}.csv')
            saved=saved[(saved.scenario=='BDE')&saved.case.isin(ids)].set_index('case')
            weights.append(saved.reset_index())
            net=Paired().cuda().to(memory_format=torch.channels_last)
            net.load_state_dict(torch.load(CACHE/f'outer{j}_{k}.pt',map_location='cpu',weights_only=True))
            net.eval()
            for keys in chunks(ids):
                x,pool0,n=bags.batch(keys,False);acts=[]
                hook=net.encoder.layer4.register_forward_hook(lambda m,i,o:acts.append(o))
                z=net(x,pool0,n,mirror=True)[0][:,-1];hook.remove()
                np.testing.assert_allclose(z.detach().cpu().numpy(),saved.loc[keys].raw.to_numpy(),atol=2.e-4,rtol=1.e-4)
                grads=torch.autograd.grad(z.sum(),acts)
                u=[(a.detach().float()*v.float().mean((2,3),keepdim=True)).sum(1) for a,v in zip(acts,grads)]
                idx=[i for key in keys for mode in bags.slots[key] for i in mode]
                heat[idx]+=(u[0]+u[1].flip(2)).cpu().numpy()
                count[idx]+=1
            del net
    assert (count==5).all()
    heat/=5.
    w=pd.concat(weights).groupby('case')[['weight_B','weight_D','weight_E']].mean().reset_index()
    w.to_csv(out/'weights.csv',index=False)
    pd.DataFrame(kernels,columns=['fold','scenario','mode','error','reliability']).to_csv(out/'kernel_weights.csv',index=False)
    c.to_csv(out/'panels.csv')
    scores.to_csv(out/'scores.csv',index=False)
    select=np.array([[g.index[(g.case==case)&(g['mod']==m)][0] for m in 'BDE'] for case in c.index])
    np.savez_compressed(out/'signed_maps.npz',m=heat[select],idx=select)
    x=np.load(CACHE/'images.npy',mmap_mode='r')
    for i in range(6):
        for h in range(3):
            cv2.imwrite(str(out/f'im{i}_{h}.jpg'),cv2.cvtColor(x[select[i,h]],cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])

def save(fig,out,key):
    for ext in ['pdf','png']:
        fig.savefig(out/(key+'.'+ext),bbox_inches='tight',pad_inches=.018,dpi=400)
    plt.close(fig)

def tag(ax,txt,x=.026,y=.964,side='top',size=7):
    ax.text(x,y,txt,va=side,ha='left',fontsize=size,color='white',fontweight='bold',transform=ax.transAxes,bbox=dict(boxstyle='square,pad=.19',fc='#102333',ec='none',alpha=.88))

def render(out):
    q=pd.read_csv(out/'panels.csv')
    scores=pd.read_csv(out/'scores.csv',float_precision='round_trip')
    s=scores[scores.model=='PairedColour']
    assert list(selected(scores).index)==list(q.case)
    heat=np.load(out/'signed_maps.npz')['m']
    def row(idx,ax,label=True):
        H=heat[idx];scale=np.max(np.abs(H))
        for j,mode in enumerate('BDE'):
            im=np.asarray(Image.open(out/f'im{idx}_{j}.jpg').convert('RGB'))
            a,b=ax[2*j:2*j+2]
            a.imshow(im)
            grey=im@np.array([.299,.587,.114])
            b.imshow(grey,cmap='gray',vmin=0,vmax=255)
            m=zoom(H[j],(49,49),order=1)/max(scale,1.e-10)
            b.imshow(m,cmap='coolwarm',vmin=-1,vmax=1,alpha=.82*np.sqrt(np.abs(m)))
            a.axis('off');b.axis('off')
            tag(a,mode)
            if j==0 and label:tag(a,'('+chr(97+idx)+')  '+['TN','TP','FP','FN','TN','FN'][idx],y=.044,side='bottom')
            if j==2:tag(b,'p = %.3f'%q.iloc[idx].p,y=.044,side='bottom',size=6.8)
    fig,aa=plt.subplots(4,6,figsize=(7.1,4.76),gridspec_kw=dict(wspace=.025,hspace=.034))
    fig.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005)
    for i in range(4):row(i,aa[i])
    save(fig,out,'activation')
    fig,aa=plt.subplots(2,3,figsize=(5.25,3.55),gridspec_kw=dict(wspace=.028,hspace=.028))
    fig.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005)
    for i in [4,5]:
        for j,mode in enumerate('BDE'):
            ax=aa[i-4,j];ax.imshow(Image.open(out/f'im{i}_{j}.jpg'));ax.axis('off')
            tag(ax,mode,size=8)
            if j==0:tag(ax,'('+chr(97+i-4)+')  '+['Benign','Malignant'][int(q.iloc[i].y)],y=.04,side='bottom',size=8)
    save(fig,out,'exams')
    for i in range(6):
        fig,aa=plt.subplots(1,6,figsize=(7.1,1.2),gridspec_kw=dict(wspace=.025))
        fig.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005)
        row(i,aa,False);save(fig,out,'individual_'+str(i+1))
    fig=plt.figure(figsize=(7.06,5.08))
    grid=fig.add_gridspec(3,6,height_ratios=[1,1,1.23],wspace=.022,hspace=.065,left=.055,right=.99,bottom=.07,top=.995)
    for j in range(2):
        idx=j+4
        row(idx,[fig.add_subplot(grid[j,i]) for i in range(6)],False)
        z=s[s.case==q.iloc[idx].case].set_index('scenario').loc[list(MODES)]
        ax=fig.add_subplot(grid[2,j*3:j*3+3])
        pos=ax.get_position();ax.set_position([pos.x0+.018*j,pos.y0,pos.width-.036,pos.height-.015])
        vals=z.p.to_numpy();threshold=z.threshold.to_numpy()
        lab=((vals>=threshold)==int(z.y.iloc[0]))
        ax.bar(range(7),vals,color=np.where(lab,'#207270','#c24633'),width=.69)
        ax.hlines(threshold,np.arange(7)-.38,np.arange(7)+.38,color='#1d2831',lw=1.65)
        ax.set(xticks=range(7),xticklabels=MODES,ylim=(0,max(.65,1.27*max(vals.max(),threshold.max()))))
        if ax.get_ylim()[1]==.65:ax.set_yticks([0,.2,.4,.6])
        ax.text(.03,.92,'('+chr(97+j)+') '+['Benign','Malignant'][int(q.iloc[idx].y)],transform=ax.transAxes,fontsize=8,fontweight='bold',va='top')
        if not j:ax.set_ylabel('Malignancy score')
        ax.tick_params(length=2,labelsize=7,pad=2)
        for u in range(7):
            ax.text(u,max(vals[u],threshold[u])+.022,'%.2f'%vals[u],ha='center',fontsize=6.5)
    save(fig,out,'switch')
    weights=pd.read_csv(out/'weights.csv')
    kernel=pd.read_csv(out/'kernel_weights.csv')
    k=kernel[kernel.scenario=='BDE'].pivot(index='fold',columns='mode',values='reliability')[list('BDE')]
    b=weights[['weight_B','weight_D','weight_E']].to_numpy()
    fig,axs=plt.subplots(1,2,figsize=(5.34,2.46),sharey=True,layout='constrained')
    for i,(a,arr) in enumerate(zip(axs,[b,k.to_numpy()])):
        a.set_ylim(.17,.53);a.set_xlim(.48,3.52)
        a.axhline(1/3,color='#6d7b83',ls=':',lw=1)
        for h,col in enumerate(['#326398','#ad5931','#16736e']):
            y=arr[:,h];rng=np.random.default_rng(2704)
            a.scatter(1+h+rng.uniform(-.18,.18,len(y)),y,s=7 if not i else 21,c=col,alpha=.34 if not i else .83,edgecolor='none')
            a.hlines(y.mean(),h+.75,h+1.25,color='#0e252d',lw=1.45)
            a.text(h+1,.184,'%.3f'%y.mean(),ha='center',fontsize=7)
        a.set_xticks([1,2,3],['B','D','E'])
        a.text(.04,.95,['(a) Patient weights','(b) Kernel weights'][i],weight='bold',va='top',transform=a.transAxes)
    axs[0].set_ylabel('Weight with all three modes')
    save(fig,out,'weights')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--from-cache',type=Path,default=None)
    args=p.parse_args()
    out=args.from_cache or OUTPUT/'illustrations'
    out.mkdir(parents=True,exist_ok=True)
    if not args.from_cache:prepare(out)
    render(out)
