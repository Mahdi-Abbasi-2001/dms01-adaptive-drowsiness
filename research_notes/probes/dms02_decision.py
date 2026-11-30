# P6: decision-rule tuning on LODO probabilities (weights chosen on the OTHER drivers' OOF predictions)
import pickle, itertools, lightgbm as lgb
from dms02_common import *
d,FS,FL=pickle.load(open('dms02_feats.pkl','rb'))
y=d.y.values; drv=d.drv.values; DR=sorted(set(drv)); S=d[['sn','sd','sa']].values; SUB=2
def M(): return lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,reg_lambda=1.0,n_jobs=8,verbose=-1,random_state=0)
def oof(X,soft):
    P=np.zeros((len(y),3))
    for k in DR:
        tr=drv!=k; idx=np.flatnonzero(tr)[::SUB]
        if soft:
            n=len(idx); Xr=np.vstack([X[idx]]*3); yr=np.repeat([0,1,2],n); w=np.concatenate([S[idx,j] for j in range(3)])
            m=M().fit(Xr,yr,sample_weight=w)
        else: m=M().fit(X[idx],y[idx])
        P[~tr]=m.predict_proba(X[~tr])
    return P
grid=np.exp(np.linspace(np.log(0.5),np.log(20),25))
def tuned(P):
    pred=np.zeros(len(y),int)
    for k in DR:
        o=drv!=k
        best=max(itertools.product(grid,grid),key=lambda w:f1_score(y[o],(P[o]*[1,w[0],w[1]]).argmax(1),average='macro'))
        pred[drv==k]=(P[drv==k]*[1,*best]).argmax(1)
    return pred
def rep(name,pred):
    a=mets(y,pred); per=[mets(y[drv==k],pred[drv==k]) for k in DR]
    print(f"{name:40s} mF1 {a['mf1']:.3f} bAcc {a['bacc']:.3f} recD {a['rec_d']:.3f} recA {a['rec_a']:.3f} | perDrv mF1 {' '.join(f'{p['mf1']:.2f}' for p in per)} worst {min(p['mf1'] for p in per):.3f}",flush=True)
from sklearn.metrics import roc_auc_score
out={}
for cfg in ['C','A','B']:
    X=FS[[c for c in FS.columns if c.split('_')[0] in CFG[cfg]]].values.astype(np.float32)
    for soft in ([True,False] if cfg=='C' else [True]):
        P=oof(X,soft); nm=f"cfg {cfg} {'soft' if soft else 'hard'}"
        out[nm]=P
        rep(nm+' argmax',P.argmax(1)); rep(nm+' tuned class weights',tuned(P))
        print('   one-vs-rest AUROC normal %.3f drowsy %.3f aggr %.3f; drowsy AUROC per driver %s'%(*[roc_auc_score(y==j,P[:,j]) for j in range(3)],' '.join(f'{roc_auc_score(y[drv==k]==1,P[drv==k,1]):.2f}' for k in DR)),flush=True)
pickle.dump(out,open('dms02_oof.pkl','wb'))
