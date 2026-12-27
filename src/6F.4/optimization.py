import numpy as np
def evaluate(L,y,g,shift,r):
    z=L+shift; correct=1+(z>0).sum(1)==y
    margin=np.where(y[:,None]>np.arange(1,5),z,-z).min(1)/g
    return correct,correct&(margin>r)
def oracle(cap,margin,correct,r):
    finite=np.isfinite(cap)&correct
    return dict(above=(margin>r)&finite,placement=(margin<=r)&(cap>r)&finite,capacity=(cap<=r)&finite,minimum_normalized_capacity_increment=np.where(finite,np.maximum(0,r-cap),0))
