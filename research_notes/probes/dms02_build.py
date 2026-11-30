import pickle,time;t=time.time()
from dms02_common import *
d=load()
FS=feats(d,list(SIG),''); FL=feats(d,list(LANE),'')
pickle.dump((d,FS,FL),open('dms02_feats.pkl','wb')); print(FS.shape,FL.shape,time.time()-t)
