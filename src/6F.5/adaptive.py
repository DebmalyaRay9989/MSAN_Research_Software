import numpy as np
import pandas as pd
import hashlib,json,datetime,zipfile
RADII=np.array([.025,.05,.1,.2])

def evaluate(L,y,g,t):
    Q=L+t
    if not np.all(np.diff(Q,axis=1)<0): raise ValueError('unordered thresholds')
    a=1+(Q>0).sum(1)==y
    margin=np.where(y[:,None]>np.arange(1,5),Q,-Q).min(1)/g
    return a,a[:,None]&(margin[:,None]>RADII)

def search(L,y,g,mode,eta=.0025):
    zero=np.zeros(4); a0,b0=evaluate(L,y,g,zero)
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=float(np.median(L[:,0]-L[:,3])); eps=min(gaps)*.01
    def score(t):
        if np.any(np.diff(t)>gaps-eps): return (-np.inf,0,0)
        a,b=evaluate(L,y,g,t)
        if a.mean()<a0.mean()-eta: return (-np.inf,0,0)
        by=[b[y==k].mean() for k in range(1,6) if np.any(y==k)]
        objective=b.mean() if mode==0 else .5*b.mean()+.5*min(by)
        return (objective,a.mean(),-np.linalg.norm(t))
    t=zero.copy(); best=score(t)
    for step in scale*np.array([.2,.1,.05,.025,.0125]):
        for sweep in range(2):
            for j in range(4):
                for sign in (-1,1):
                    v=t.copy(); v[j]+=sign*step
                    q=score(v)
                    if q>best: t,best=v,q
    return t

def run(data,root,inputs):
    rng=np.random.default_rng(20261226); customers=sorted(data.customer_id.unique()); assignment={c:i%5 for i,c in enumerate(rng.permutation(customers))}
    rows=[]; paired=[]; selections=[]
    for (m,s),d in data.groupby(['model','seed']):
        L=d[['logit'+str(j) for j in range(4)]].to_numpy(); y=d.true_severity.to_numpy(); g=d.gradient.to_numpy(); c=d.customer_id.to_numpy(); f=np.array([assignment[x] for x in c]); a0,b0=evaluate(L,y,g,np.zeros(4))
        for outer in range(5):
            tr=f!=outer; te=~tr; candidates=[]
            for mode in (0,1):
                aa=[]; bb=[]; base=[]
                for inner in range(5):
                    if inner==outer: continue
                    fit=tr&(f!=inner); val=f==inner
                    t=search(L[fit],y[fit],g[fit],mode)
                    a,b=evaluate(L[val],y[val],g[val],t); aa.extend(a); bb.extend(b); base.extend(a0[val])
                gain=np.mean(bb)-b0[tr].mean(); delta=np.mean(aa)-np.mean(base)
                candidates.append((gain if delta>=-.0025 else -np.inf,mode,delta))
            gain,mode,delta=max(candidates); t=search(L[tr],y[tr],g[tr],mode) if gain>0 else np.zeros(4)
            a,b=evaluate(L[te],y[te],g[te],t)
            selections.append(dict(model=m,seed=int(s),fold=outer,mode=mode,inner_gain=gain if np.isfinite(gain) else None,inner_accuracy_delta=delta,**{f'offset{i}':v for i,v in enumerate(t)}))
            for j,r in enumerate(RADII):
                for level in range(0,6):
                    k=np.ones(len(a),bool) if level==0 else y[te]==level
                    rows.append(dict(model=m,seed=s,fold=outer,radius=r,severity=level,n=int(k.sum()),correct=int(a[k].sum()),above=int(b[k,j].sum()),baseline_correct=int(a0[te][k].sum()),baseline_above=int(b0[te][k,j].sum())))
                for customer in np.unique(c[te]):
                    k=c[te]==customer; paired.append(dict(model=m,customer=customer,radius=r,n=int(k.sum()),gain=int(b[k,j].sum()-b0[te][k,j].sum()),accuracy_gain=int(a[k].sum()-a0[te][k].sum())))
        print('[PASS]',m,s,flush=True)
    for p,h in inputs.items():
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h: raise ValueError('input changed')
    out=root/('MS_05D_2D_6G_6F_5_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir()
    ft=pd.DataFrame(rows); ft.to_csv(out/'Crossfit.csv',index=False); pd.DataFrame(selections).to_csv(out/'Selections.csv',index=False)
    ft.groupby(['model','radius','severity'])[['n','correct','above','baseline_correct','baseline_above']].sum().reset_index().to_csv(out/'Tradeoffs.csv',index=False)
    boot=[]
    for (m,r),d in pd.DataFrame(paired).groupby(['model','radius']):
        a=d.groupby('customer')[['n','gain','accuracy_gain']].sum().to_numpy(); b=a[rng.integers(0,len(a),(2000,len(a)))].sum(1); ci=np.quantile(b[:,1:]/b[:,:1],[.025,.975],axis=0); point=a.sum(0); boot.append(dict(model=m,radius=r,gain=point[1]/point[0],accuracy_gain=point[2]/point[0],lo=ci[0,0],hi=ci[1,0],accuracy_lo=ci[0,1],accuracy_hi=ci[1,1]))
    pd.DataFrame(boot).to_csv(out/'Customer_bootstrap.csv',index=False)
    (out/'Report.json').write_text(json.dumps(dict(stage='6F.5',status='EXPLORATORY_COMPLETE',fresh_validation=False,formal_certificate=False,training=False,accuracy_tolerance=.0025,bootstrap='conditional on fitted folds; not refit uncertainty',input_files=len(inputs)),indent=2))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}; (out/'Evidence_SHA256.json').write_text(json.dumps(manifest,indent=2))
    zpath=out/'MSAN_6G_6F_5_Review.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p!=zpath:z.write(p,p.name)
    print(zpath,hashlib.sha256(zpath.read_bytes()).hexdigest())
