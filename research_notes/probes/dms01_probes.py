import pickle, time, sys
from dms01_common import *
d,F=pickle.load(open('dms01_feats.pkl','rb'))
y=d.label.values; drv=d.drv.values; seq=d.seq.values
DR=sorted(set(drv)); SUB=3
pos=d.groupby('seq').cumcount().values
def lodo(X, name, extra_mask=None):
    P=np.zeros(len(y)); 
    for k in DR:
        tr=(drv!=k); te=~tr
        idx=np.flatnonzero(tr)[::SUB]
        m=hgb().fit(X[idx],y[idx]); P[te]=m.predict_proba(X[te])[:,1]
    report(P,name); return P
def report(P,name,thr=0.5):
    rows=[]
    for k in DR:
        te=drv==k; rows.append(metrics(y[te],P[te],thr))
    df=pd.DataFrame(rows,index=DR)
    ss=pos>=1800  # steady-state frames (>=60 s into sequence)
    print(f"{name:28s} pooledAUC {roc_auc_score(y,P):.3f} | perDrvAUC {' '.join(f'{a:.3f}' for a in df.auc)} worst {df.auc.min():.3f} mean {df.auc.mean():.3f} | rec@5%FAR mean {df.rec5.mean():.3f} worst {df.rec5.min():.3f} | mF1 mean {df.mf1.mean():.3f} worst {df.mf1.min():.3f} | ssAUC {roc_auc_score(y[ss],P[ss]):.3f}",flush=True)
def baseline(score,name):
    # threshold picked on the 3 training drivers maximizing macro-F1; AUROC threshold-free
    P=np.zeros(len(y)); rows=[]
    for k in DR:
        tr=drv!=k; te=~tr
        qs=np.quantile(score[tr],np.linspace(0.02,0.98,49))
        best=max(qs,key=lambda t:f1_score(y[tr],(score[tr]>=t).astype(int),average='macro'))
        P[te]=score[te]; rows.append(f1_score(y[te],(score[te]>=best).astype(int),average='macro'))
    aucs=[roc_auc_score(y[drv==k],score[drv==k]) for k in DR]
    r5=[rec_at_far(y[drv==k],score[drv==k]) for k in DR]
    print(f"{name:28s} pooledAUC {roc_auc_score(y,score):.3f} | perDrvAUC {' '.join(f'{a:.3f}' for a in aucs)} worst {min(aucs):.3f} mean {np.mean(aucs):.3f} | rec@5%FAR mean {np.mean(r5):.3f} worst {min(r5):.3f} | mF1(train-thr) mean {np.mean(rows):.3f} worst {min(rows):.3f}",flush=True)

print("== P1/P2 LODO (4 folds) ==")
R,C,O=F['raw'],F['cal'],F['orc']
baseline(-d.ear.values,'B0 -EAR instantaneous')
baseline(R['r_perclos1_900'].values,'B1 PERCLOS30s thr.21')
baseline(R['r_perclos1_1800'].values,'B2 PERCLOS60s thr.21')
baseline(C['c_perclos1_900'].values,'B3 PERCLOS30s self-cal')
baseline(-R['r_m1800' if 'r_m1800' in R else 'r_m900'].values,'B4 -mean EAR 30s')
preds={}
for name,X in [('M raw (no norm)',R),('M causal self-cal',C),('M raw+self-cal',pd.concat([R,C],axis=1)),
               ('M oracle drv-z',O),('M raw+oracle-z',pd.concat([R,O],axis=1))]:
    preds[name]=lodo(X.values.astype(np.float32),name)
# time leak check: a model given only sequence position (forbidden; just to size the shortcut)
lodo(np.c_[pos].astype(np.float32),'X frame-position only (LEAK)')
lodo(pd.concat([R,C],axis=1).assign(pos=pos).values.astype(np.float32),'X raw+cal+position (LEAK)')

print("\n== P3 personalised upper bounds (leave-one-sequence-out) ==")
X=pd.concat([R,C],axis=1).values.astype(np.float32)
for mode in ['within-driver only','all drivers + own other seqs']:
    P=np.zeros(len(y))
    for s in sorted(set(seq)):
        te=seq==s; k=s.split('_')[0]
        tr=(~te)&((drv==k) if mode.startswith('within') else True)
        idx=np.flatnonzero(tr)[::SUB]
        P[te]=hgb().fit(X[idx],y[idx]).predict_proba(X[te])[:,1]
    report(P,'LOSO '+mode)
    preds['LOSO '+mode]=P
Xo=O.values.astype(np.float32); P=np.zeros(len(y))
for s in sorted(set(seq)):
    te=seq==s; k=s.split('_')[0]; tr=(~te)&(drv==k); idx=np.flatnonzero(tr)[::SUB]
    P[te]=hgb().fit(Xo[idx],y[idx]).predict_proba(Xo[te])[:,1]
report(P,'LOSO within-drv oracle-z')

print("\n== P4 per-scenario AUROC (pooled over drivers; frames of that scenario + all nonsleepy as negatives) ==")
sc=d.sc.values
for name in ['M raw+self-cal','M oracle drv-z','LOSO within-driver only']:
    P=preds[name]; out=[]
    for s_ in ['sleepyCombination','slowBlinkWithNodding','yawning']:
        m=(sc==s_)|(sc=='nonsleepyCombination')
        mi=(sc==s_)
        # within-scenario-only AUROC (positives vs negatives inside the drowsy-scenario videos)
        out.append(f"{s_[:10]}: vsNonsleepy {roc_auc_score(y[m],P[m]):.3f} withinScen {roc_auc_score(y[mi],P[mi]):.3f}")
    print(f"{name:26s}", ' | '.join(out))
    # per-sequence within AUROC for mixed sequences
    ws=[]
    for s in sorted(set(seq)):
        m=seq==s
        if 0<y[m].mean()<1: ws.append((s,roc_auc_score(y[m],P[m])))
    print('   within-sequence AUROC (mixed seqs): median %.3f min %.3f max %.3f' % (np.median([w for _,w in ws]),min(w for _,w in ws),max(w for _,w in ws)))
    print('   ', ', '.join(f"{s.replace('Combination','C').replace('slowBlinkWithNodding','nod')}:{w:.2f}" for s,w in ws))

print("\n== P5 label structure ==")
seqlab=d.groupby('seq').label.transform('mean').values
print('AUROC of sequence-mean label (scenario/sequence identity oracle): %.3f' % roc_auc_score(y,seqlab))
scl=d.groupby('sc').label.transform('mean').values
print('AUROC of scenario prior P(y|scenario): %.3f' % roc_auc_score(y,scl))
print('AUROC of scenario prior + position (pos>=300 within drowsy scenarios):', round(roc_auc_score(y,scl*(pos>=300)+0.01*scl),3))
print('frac positives among frames with pos<300 in drowsy scen: %.3f, pos>=300: %.3f'%(y[(pos<300)&(sc!='nonsleepyCombination')].mean(), y[(pos>=300)&(sc!='nonsleepyCombination')].mean()))
# per-driver mean EAR and label split
print(d.groupby(['drv','label']).ear.agg(['mean','std','count']).unstack())
print('per-sequence mean EAR AUROC (seq-level, drowsy-share>0.5 as label):')
sq=d.groupby('seq').agg(ear=('ear','mean'),lab=('label','mean'))
print('  seq-level AUROC(-meanEAR) = %.3f over %d seqs'%(roc_auc_score(sq.lab>0.5,-sq.ear),len(sq)))
pickle.dump(preds,open('dms01_preds.pkl','wb'))
