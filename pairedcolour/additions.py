"""Simultaneous paired exploratory contrasts for all strict supersets."""
from . import MODES, OUTPUT
from .evaluate import weighted,numbers
import numpy as np
import pandas as pd

def analyze(frame):
    x=frame[frame.model=='PairedColour'].copy()
    assert len(x)==246*7 and not x.duplicated(['case','scenario']).any()
    record=x.sort_values(['outer','case'])
    rng=np.random.default_rng(99887)
    metrics=[]
    for fold,d in record.groupby('outer'):
        cases=d.case.unique()
        n=len(cases)
        counts=rng.multinomial(n,np.ones(n)/n,5000).astype('int16')
        w=np.vstack([np.ones(n,dtype='int16'),counts])
        v=[]
        for mode in MODES:
            sub=d[d.scenario==mode]
            assert list(sub.case)==list(cases)
            v.append(weighted(*numbers(sub),w))
        metrics.append(np.stack(v))
    m=np.mean(metrics,axis=0)
    pairs=[(i,j) for i,a in enumerate(MODES) for j,b in enumerate(MODES) if set(a)<set(b)]
    assert len(pairs)==12
    delta=np.stack([m[j]-m[i] for i,j in pairs])
    # Simultaneous bands over 12 contrasts per endpoint. Freeze bootstrap SD at each contrast.
    se=np.nanstd(delta[:,1:],axis=1,ddof=1)
    z=(delta[:,1:]-delta[:,:1])/np.where(se[:,None,:]>1.e-12,se[:,None,:],np.inf)
    mult=np.nanquantile(np.nanmax(np.abs(z),axis=0),.95,axis=0)
    lo=delta[:,0]-mult*se
    hi=delta[:,0]+mult*se
    y=record.drop_duplicates('case').y.to_numpy()
    rows=[]
    for h,(i,j) in enumerate(pairs):
        a,b=MODES[i],MODES[j]
        t=dict(start=a,end=b)
        for s,name in enumerate(['auc','brier','sensitivity','specificity']):
            t[name]=delta[h,0,s]
            t[name+'_lo']=lo[h,s]
            t[name+'_hi']=hi[h,s]
        for fixed,suffix in [(False,''),(True,'_fixed')]:
            def hit(mask):
                d=record[record.scenario==mask]
                return ((d.p>=(.5 if fixed else d.threshold))==d.y).to_numpy()
            r=hit(a)
            s=hit(b)
            for k,label in [(0,'benign'),(1,'malignant')]:
                t['corrected_'+label+suffix]=np.sum((y==k)&~r&s)
                t['introduced_'+label+suffix]=np.sum((y==k)&r&~s)
        rows.append(t)
    return pd.DataFrame(rows)

if __name__=='__main__':
    t=analyze(pd.read_csv(OUTPUT/'cv_ensemble.csv'))
    t.to_csv(OUTPUT/'additions.csv',index=False)
