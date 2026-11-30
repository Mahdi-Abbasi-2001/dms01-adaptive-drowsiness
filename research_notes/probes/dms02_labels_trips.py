import pickle
from dms02_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d,FS,FL=pickle.load(open('dms02_feats.pkl','rb'))
print('== P3 label dynamics ==')
S=d[['sn','sd','sa']]
for lag in (1,5,10,30,60,120,300):
    ac=[]
    for t,g in d.groupby('trip'):
        for c in ('sn','sd','sa'):
            v=g[c].values
            if len(v)>lag+10 and v.std()>0: ac.append(np.corrcoef(v[:-lag],v[lag:])[0,1])
    print(f'ratio autocorr lag {lag:3d}s: mean {np.nanmean(ac):.3f}')
dd=d.groupby('trip')[['sn','sd','sa']].diff().abs()
print('mean |delta ratio| per second:',dd.mean().round(4).to_dict(),' p99:',dd.quantile(.99).round(3).to_dict())
yl=d.y.values; sw=(d.y!=d.groupby('trip').y.shift(1))&d.groupby('trip').cumcount().gt(0)
seg=d.assign(seg=sw.groupby(d.trip).cumsum()).groupby(['trip','seg']).size()
print('label switches total %d over %d trips; segment length median %.0f s, mean %.0f, p10 %.0f, p90 %.0f'%(sw.sum(),d.trip.nunique(),seg.median(),seg.mean(),seg.quantile(.1),seg.quantile(.9)))
prog=d.groupby('trip').cumcount()/d.groupby('trip').trip.transform('size')
d['prog']=pd.cut(prog,[0,.05,.1,.2,.4,.6,.8,1.0],include_lowest=True)
maj=d.groupby('trip').y.transform(lambda s:np.bincount(s,minlength=3).argmax())
print('by trip progress: class shares, agreement with trip majority, ratio entropy:')
H=-(S.clip(1e-9)*np.log(S.clip(1e-9))).sum(1)
print(pd.DataFrame({'n':d.groupby('prog').size(),'normal':d.groupby('prog').y.apply(lambda s:(s==0).mean()),'drowsy':d.groupby('prog').y.apply(lambda s:(s==1).mean()),
   'aggr':d.groupby('prog').y.apply(lambda s:(s==2).mean()),'agree_maj':(d.y==maj).groupby(d.prog).mean(),'entropy':H.groupby(d.prog).mean()}).round(3))
print('first 60 s of every trip: share labelled normal = %.3f; first 10 s ratio_normal mean = %.3f'%((d.y[d.groupby('trip').cumcount()<60]==0).mean(), d.sn[d.groupby('trip').cumcount()<10].mean()))
# is it cumulative? compare ratio to expanding mean of itself
print('corr(ratio_drowsy, trip progress) per trip mean: %.3f'%d.groupby('trip').apply(lambda g:np.corrcoef(g.sd,np.arange(len(g)))[0,1] if g.sd.std()>0 else np.nan).mean())
print('label upper bound if we knew ratio 10 s ago (persistence): mF1 %.3f'%mets(d.y.values[10:][d.trip.values[10:]==d.trip.values[:-10]], d.y.values[:-10][d.trip.values[10:]==d.trip.values[:-10]])['mf1'])
print('soft-label margin: share of seconds where top-2 ratio gap < 0.1: %.3f'%(np.sort(S.values,1)[:,-1]-np.sort(S.values,1)[:,-2]<0.1).mean())

print('\n== P4 trip-level ==')
tr=d.groupby('trip').agg(drv=('drv','first'),n=('y','size'),maj=('y',lambda s:np.bincount(s,minlength=3).argmax()),
     mn=('sn','mean'),md=('sd','mean'),ma=('sa','mean'),fd=('y',lambda s:(s==1).mean()),fa=('y',lambda s:(s==2).mean()))
# scripted-behaviour proxy: dominant non-normal mass
tr['beh']=np.where(tr.fa>0.3,2,np.where(tr.fd>0.1,1,0))
print(tr.round(2).to_string())
print('trip majority counts', tr.maj.value_counts().to_dict(), '| behaviour-proxy counts (aggr if >30%% aggr secs, drowsy if >10%% drowsy secs)', tr.beh.value_counts().to_dict())
# trip aggregate features from raw signals
cols=list(SIG.values())
agg=[]
for t,g in d.groupby('trip'):
    r={}
    for k,c in SIG.items():
        v=g[c].values.astype(float); dv=np.diff(v)
        r.update({f'{k}_mean':v.mean(),f'{k}_std':v.std(),f'{k}_q05':np.quantile(v,.05),f'{k}_q95':np.quantile(v,.95),f'{k}_jstd':dv.std(),f'{k}_jabs':np.abs(dv).mean()})
    agg.append(pd.Series(r,name=t))
A=pd.DataFrame(agg).loc[tr.index]
cfgcols={c:[x for x in A.columns if x.split('_')[0] in CFG[c]] for c in 'ABC'}
for target in ('maj','beh'):
    yt=tr[target].values
    for c in 'ABC':
        for mname,mk in [('logreg',lambda:make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=2000,class_weight='balanced'))),
                         ('RF',lambda:RandomForestClassifier(300,min_samples_leaf=2,class_weight='balanced',random_state=0))]:
            P=np.zeros(len(tr),int)
            for k in sorted(tr.drv.unique()):
                te=(tr.drv==k).values
                if len(set(yt[~te]))<2: P[te]=yt[~te][0]; continue
                P[te]=mk().fit(A[cfgcols[c]].values[~te],yt[~te]).predict(A[cfgcols[c]].values[te])
            m=mets(yt,P)
            print(f'trip-level LODO target={target} cfg {c} {mname:6s}: acc {np.mean(P==yt):.3f} mF1 {m["mf1"]:.3f} bAcc {m["bacc"]:.3f} drowsyRec {m["rec_d"]:.2f} aggrRec {m["rec_a"]:.2f}')
    # broadcast trip prediction to frames vs frame labels using best C RF
