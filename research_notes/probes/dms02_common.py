import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score
DIR='/run/media/mahdi/dev/kitonext/data/dms02/'
RC=['Ratio normal (base 1)','Ratio drowsy (base 1)','Ratio aggressive (base 1)']
SIG={'spd':'Speed (km/h)','ax':'Acceleration in X (Gs)','ay':'Acceleration in Y (Gs)','az':'Acceleration in Z (Gs)',
     'kx':'Acceleration in X filtered by KF (Gs)','ky':'Acceleration in Y filtered by KF (Gs)','kz':'Acceleration in Z filtered by KF (Gs)',
     'roll':'Roll (degrees)','pitch':'Pitch (degrees)','yaw':'Yaw (degrees)','dcourse':'Difcourse: course variation (degrees)'}
LANE={'lx':'X: car position relative to lane center (meters)','lphi':'Phi: car angle relative to lane curvature (degrees)',
      'lw':'W: road width (meters)','lstate':'State of the lane det. algorithm [-1=calibrating, 0=initializing, 1=undetected, 2=detected/running]',
      'ldist':'Distance to ahead vehicle in current lane (meters) [value -1 means no car is detected in front]',
      'lttc':'Time of impact to ahead vehicle (seconds) [distance related to own speed]'}
CFG={'A':['spd'],'B':['spd','ax','ay','az','kx','ky','kz'],'C':list(SIG)}
def load():
    out=[]
    for i in range(1,7):
        d=pd.read_csv(f'{DIR}D{i}_merged.csv')
        u=d['Unnamed: 0'].values; d['trip']=f'D{i}_t'+pd.Series(np.r_[0,np.cumsum(np.diff(u)<0)]).astype(str).values
        d['drv']=f'D{i}'; out.append(d)
    d=pd.concat(out,ignore_index=True)
    d=d.sort_values(['trip','Timestamp (seconds)'],kind='stable').reset_index(drop=True)
    d['y']=d[RC].values.argmax(1)
    S=d[RC].values; d[['sn','sd','sa']]=S/S.sum(1,keepdims=True)
    return d
def feats(d, cols, prefix, wins=(10,30,60,120)):
    F={}
    for k in cols:
        s=d[k] if k in d else None
        s=d[SIG.get(k,LANE.get(k))].astype(float)
        g=s.groupby(d.trip)
        ds=s-g.shift(1)                       # jerk / first difference
        dg=ds.groupby(d.trip)
        F[f'{k}_v']=s; F[f'{k}_d']=ds
        for w in wins:
            r=g.rolling(w,min_periods=1)
            mn=r.min().reset_index(level=0,drop=True); mx=r.max().reset_index(level=0,drop=True)
            m=r.mean().reset_index(level=0,drop=True)
            F[f'{k}_m{w}']=m; F[f'{k}_s{w}']=r.std().reset_index(level=0,drop=True)
            F[f'{k}_rg{w}']=mx-mn
            F[f'{k}_q10_{w}']=r.quantile(.1).reset_index(level=0,drop=True)
            F[f'{k}_q90_{w}']=r.quantile(.9).reset_index(level=0,drop=True)
            F[f'{k}_jabs{w}']=ds.abs().groupby(d.trip).rolling(w,min_periods=1).mean().reset_index(level=0,drop=True)
            F[f'{k}_jstd{w}']=dg.rolling(w,min_periods=2).std().reset_index(level=0,drop=True)
            # zero crossings of the de-meaned signal (sign changes of s - rolling mean)
            sgn=np.sign(s-m); zc=(sgn!=sgn.groupby(d.trip).shift(1)).astype(float)
            F[f'{k}_zc{w}']=zc.groupby(d.trip).rolling(w,min_periods=1).mean().reset_index(level=0,drop=True)
            # Nyquist-band energy at 1 Hz sampling: energy of 2nd difference (highest freq) vs total variance
            d2=(ds-dg.shift(1))**2
            F[f'{k}_hf{w}']=d2.groupby(d.trip).rolling(w,min_periods=1).mean().reset_index(level=0,drop=True)
        F[f'{k}_dev60']=s-F[f'{k}_m60']
    return pd.DataFrame(F).add_prefix(prefix)
def mets(y,p):
    return dict(mf1=f1_score(y,p,average='macro'),bacc=balanced_accuracy_score(y,p),
                rec_d=recall_score(y,p,labels=[1],average='macro',zero_division=0),
                rec_a=recall_score(y,p,labels=[2],average='macro',zero_division=0))
