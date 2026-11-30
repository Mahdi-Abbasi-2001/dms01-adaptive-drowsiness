import pickle
from dms01_common import *
d,F=pickle.load(open('dms01_feats.pkl','rb')); preds=pickle.load(open('dms01_preds.pkl','rb'))
y=d.label.values; drv=d.drv.values; seq=d.seq.values; DR=sorted(set(drv)); pos=d.groupby('seq').cumcount().values
X=pd.concat([F['raw'],F['cal']],axis=1).values.astype(np.float32)
print('== warm-up check: within-sequence AUROC on frames pos>=900 (30 s), sequences still mixed ==')
for name in ['M raw+self-cal','M oracle drv-z']:
    P=preds[name]; ws=[]
    for s in sorted(set(seq)):
        m=(seq==s)&(pos>=900)
        if 0.02<y[m].mean()<0.98: ws.append((s,roc_auc_score(y[m],P[m]),y[m].mean()))
    print(name, 'n=%d median %.3f mean %.3f'%(len(ws),np.median([w for _,w,_ in ws]),np.mean([w for _,w,_ in ws])), ' '.join(f"{s[:3]}{s.split('_')[1][:2]}{s.split('_')[2][:4]}:{w:.2f}" for s,w,_ in ws))
    m=pos>=900; print('   pooled AUROC pos>=900: %.3f; per-driver: %s'%(roc_auc_score(y[m],P[m]),' '.join(f'{roc_auc_score(y[m&(drv==k)],P[m&(drv==k)]):.3f}' for k in DR)))
print('== seed / subsample variance of LODO raw+self-cal ==')
for seed,off in [(1,1),(2,2),(3,0)]:
    P=np.zeros(len(y))
    for k in DR:
        tr=drv!=k; idx=np.flatnonzero(tr)[off::3]
        P[~tr]=hgb(seed).fit(X[idx],y[idx]).predict_proba(X[~tr])[:,1]
    print(f'seed{seed} off{off}: perDrvAUC', ' '.join(f'{roc_auc_score(y[drv==k],P[drv==k]):.3f}' for k in DR), 'pooled %.3f'%roc_auc_score(y,P))
print('== optimistic personalised ceiling: within-driver blocked 5-fold (60 s blocks, all sequences of the driver) ==')
blk=(pos//1800); P=np.zeros(len(y))
for k in DR:
    m=drv==k; fold=(pd.factorize(pd.Series(seq[m]+'_'+blk[m].astype(str)))[0])%5
    Pi=np.zeros(m.sum()); Xi=X[m]; yi=y[m]
    for f in range(5):
        te=fold==f; idx=np.flatnonzero(~te)[::3]
        Pi[te]=hgb().fit(Xi[idx],yi[idx]).predict_proba(Xi[te])[:,1]
    P[m]=Pi
    print(k, 'AUROC %.3f rec@5%%FAR %.3f mF1 %.3f'%tuple(metrics(yi,Pi).values()))
print('== same, pooled across all drivers (random 60 s blocks, i.e. driver seen in training) ==')
fold=pd.factorize(pd.Series(seq+'_'+blk.astype(str)))[0]%5; P=np.zeros(len(y))
for f in range(5):
    te=fold==f; idx=np.flatnonzero(~te)[::3]; P[te]=hgb().fit(X[idx],y[idx]).predict_proba(X[te])[:,1]
print('per-driver AUROC',' '.join(f'{roc_auc_score(y[drv==k],P[drv==k]):.3f}' for k in DR),'pooled %.3f'%roc_auc_score(y,P), 'mF1 %.3f'%f1_score(y,P>=.5,average='macro'))
