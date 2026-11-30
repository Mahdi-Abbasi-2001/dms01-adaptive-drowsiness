import pickle,sys,time
from dms02_common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
d,FS,FL=pickle.load(open('dms02_feats.pkl','rb'))
y=d.y.values; drv=d.drv.values; trip=d.trip.values; DR=sorted(set(drv)); SUB=2
import lightgbm as lgb
def clf(): return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,reg_lambda=1.0,class_weight='balanced',n_jobs=8,verbose=-1,random_state=0)
def cols_for(keys,F): return [c for c in F.columns if c.split('_')[0] in keys]
def run(X,name,target=None,groups=drv,eval_y=None,mode='hard'):
    t0=time.time(); yt=y if target is None else target; ye=y if eval_y is None else eval_y
    P=np.zeros(len(y),int); G=sorted(set(groups))
    for k in G:
        tr=groups!=k; te=~tr; idx=np.flatnonzero(tr)[::SUB]
        if mode=='hard':
            P[te]=clf().fit(X[idx],yt[idx]).predict(X[te])
        elif mode=='softreg':
            S=d[['sn','sd','sa']].values; pr=np.zeros((te.sum(),3))
            for j in range(3):
                pr[:,j]=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,n_jobs=8,verbose=-1,random_state=0).fit(X[idx],S[idx,j]).predict(X[te])
            # rescale by class prior so argmax is not always 'normal' (balanced decision)
            pr=pr/S[idx].mean(0); P[te]=pr.argmax(1)
        elif mode=='softw':  # soft targets via 3x replicated rows with ratio weights, balanced by class mass
            S=d[['sn','sd','sa']].values; n=len(idx); Xr=np.vstack([X[idx]]*3); yr=np.repeat([0,1,2],n)
            w=np.concatenate([S[idx,j] for j in range(3)]); mass=np.array([S[idx,j].sum() for j in range(3)]); w=w/mass[yr]
            m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,n_jobs=8,verbose=-1,random_state=0).fit(Xr,yr,sample_weight=w*len(w))
            P[te]=m.predict(X[te])
    rows={k:mets(ye[drv==k],P[drv==k]) for k in DR}; df=pd.DataFrame(rows).T; a=mets(ye,P)
    print(f"{name:34s} pooled mF1 {a['mf1']:.3f} bAcc {a['bacc']:.3f} recD {a['rec_d']:.3f} recA {a['rec_a']:.3f} | perDrv mF1 {' '.join(f'{v:.2f}' for v in df.mf1)} worst {df.mf1.min():.3f} | perDrv recD {' '.join(f'{v:.2f}' for v in df.rec_d)} ({time.time()-t0:.0f}s)",flush=True)
    return P
which=sys.argv[1] if len(sys.argv)>1 else 'all'
if which in('all','p1'):
    print('== P1 LODO causal window features =='); 
    for c in 'ABC':
        X=FS[cols_for(CFG[c],FS)].values.astype(np.float32); run(X,f'cfg {c} ({X.shape[1]} feats)')
    # narrow windows only, to compare against earlier quick result
    X=FS[[c for c in FS.columns if c.endswith(('_m10','_s10','_m60','_s60'))]].values.astype(np.float32); run(X,'C mean/std 10+60s only (old style)')
if which in('all','p1b'):
    print('== P1b cfg C + long causal context (300 s windows + trip-so-far expanding stats) ==')
    g=d.groupby('trip'); L={}
    for k,c in SIG.items():
        s_=d[c].astype(float); ds=s_-s_.groupby(d.trip).shift(1)
        L[k+'_m300']=s_.groupby(d.trip).rolling(300,min_periods=1).mean().reset_index(level=0,drop=True)
        L[k+'_s300']=s_.groupby(d.trip).rolling(300,min_periods=2).std().reset_index(level=0,drop=True)
        L[k+'_em']=s_.groupby(d.trip).expanding().mean().reset_index(level=0,drop=True)
        L[k+'_es']=s_.groupby(d.trip).expanding(min_periods=2).std().reset_index(level=0,drop=True)
        L[k+'_ejs']=ds.groupby(d.trip).expanding(min_periods=2).std().reset_index(level=0,drop=True)
        L[k+'_ej300']=ds.abs().groupby(d.trip).rolling(300,min_periods=1).mean().reset_index(level=0,drop=True)
    L=pd.DataFrame(L)
    run(np.c_[FS.values,L.values].astype(np.float32),'C + 300s + trip-so-far')
    L2=L[[c for c in L.columns if not c.endswith(('_em','_es','_ejs'))]]
    run(np.c_[FS.values,L2.values].astype(np.float32),'C + 300s only')
if which in('all','p2'):
    print('== P2 diagnostic: + lane-camera columns ==')
    XC=FS.values.astype(np.float32); XL=FL.values.astype(np.float32)
    run(np.c_[XC,XL],'C + lane (diagnostic)'); run(XL,'lane only (diagnostic)')
    lx=[c for c in FL.columns if c.split('_')[0] in ('lx','lphi')]
    run(np.c_[XC,FL[lx].values],'C + lane X/Phi only')
if which in('all','p5'):
    print('== P5 soft vs hard (cfg C) ==')
    X=FS.values.astype(np.float32)
    run(X,'hard argmax, class_weight balanced'); run(X,'soft: 3x HGB regression -> prior-scaled argmax',mode='softreg'); run(X,'soft: weighted replicated rows',mode='softw')
if which in('all','p3'):
    print('== P3 trip-majority target ==')
    X=FS.values.astype(np.float32)
    maj=d.groupby('trip').y.transform(lambda s:np.bincount(s,minlength=3).argmax()).values
    print('oracle: predict trip-majority for every second vs frame labels:',{k:round(v,3) for k,v in mets(y,maj).items()})
    run(X,'train on trip-majority, eval vs trip-majority',target=maj,eval_y=maj)
    run(X,'train on trip-majority, eval vs frame label',target=maj)
    print('== personalised ceiling: leave-one-TRIP-out (all drivers incl. own other trips), cfg C ==')
    run(X,'LOTO cfg C',groups=trip)
