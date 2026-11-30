import time, pickle; t=time.time()
from dms01_common import *
d=load(); F=build_all(d)
pickle.dump((d,F),open('dms01_feats.pkl','wb'))
print({k:v.shape for k,v in F.items()}, time.time()-t)
