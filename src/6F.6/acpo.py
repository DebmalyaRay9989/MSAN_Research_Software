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

def metrics(a,b,y,a0,b0):
    delta=a.mean()-a0.mean()
    rg=(b.astype(float)-b0).mean(0)
    groups=[y==k for k in range(1,6) if np.any(y==k)]
    sg=np.array([(b[k].astype(float)-b0[k]).mean() for k in groups])
    ag=np.array([a[k].mean()-a0[k].mean() for k in groups])
    return delta,rg,sg,ag

def objective(a,b,y,a0,b0,mode):
    da,rg,sg,ag=metrics(a,b,y,a0,b0)
    if da<-.0025-1e-12 or min(ag)<-.02-1e-12: return -np.inf
    if mode==0: return float(rg.mean())
    if mode==1: return float(.5*rg.mean()+.25*rg.min()+.25*sg.min())
    return float(.5*rg.mean()+.5*np.sort(sg)[:2].mean())

def search(L,y,g,mode,eta=.0025):
    zero=np.zeros(4); a0,b0=evaluate(L,y,g,zero)
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=float(np.median(L[:,0]-L[:,3])); eps=min(gaps)*.01
    bound=.25*scale
    def score(t):
        if np.max(abs(t))>bound or np.any(np.diff(t)>gaps-eps): return (-np.inf,0,0)
        a,b=evaluate(L,y,g,t)
        return (objective(a,b,y,a0,b0,mode),a.mean(),-np.linalg.norm(t))
    t=zero.copy(); best=score(t)
    directions=list(np.eye(4))+[np.eye(4)[j]+sign*np.eye(4)[j+1] for j in range(3) for sign in (-1,1)]+[np.ones(4),np.array([1,-1,1,-1])]
    for step in scale*np.array([.1,.05,.025,.0125]):
        for direction in directions:
            for sign in (-1,1):
                v=t+sign*step*direction; q=score(v)
                if q>best: t,best=v,q
        for j in range(4):
            events=np.concatenate([-L[:,j], *[-L[:,j]+sign*r*g for r in RADII for sign in (-1,1)]])
            events=events[abs(events-t[j])<=step]
            if len(events):
                for e in np.quantile(events,[.1,.3,.5,.7,.9]):
                    for z in (np.nextafter(e,-np.inf),np.nextafter(e,np.inf)):
                        v=t.copy(); v[j]=z; q=score(v)
                        if q>best: t,best=v,q
    return t

def run(data,root,inputs):
    rng=np.random.default_rng(20261226); customers=sorted(data.customer_id.unique()); assignment={c:i%5 for i,c in enumerate(rng.permutation(customers))}
    rows=[]; paired=[]; selections=[]
    for (m,s),d in data.groupby(['model','seed']):
        L=d[['logit'+str(j) for j in range(4)]].to_numpy(); y=d.true_severity.to_numpy(); g=d.gradient.to_numpy(); c=d.customer_id.to_numpy(); f=np.array([assignment[x] for x in c]); a0,b0=evaluate(L,y,g,np.zeros(4))
        for outer in range(5):
            tr=f!=outer; te=~tr; candidates=[]
            for mode in (0,1,2):
                aa=[]; bb=[]; base=[]; baseb=[]; yy=[]
                for inner in range(5):
                    if inner==outer: continue
                    fit=tr&(f!=inner); val=f==inner
                    t=search(L[fit],y[fit],g[fit],mode)
                    a,b=evaluate(L[val],y[val],g[val],t); aa.extend(a); bb.extend(b); base.extend(a0[val]); baseb.extend(b0[val]); yy.extend(y[val])
                gain=objective(np.asarray(aa),np.asarray(bb),np.asarray(yy),np.asarray(base),np.asarray(baseb),mode); delta=np.mean(aa)-np.mean(base)
                candidates.append((gain if delta>=-.0025 else -np.inf,mode,delta))
            gain,mode,delta=max(candidates); t=search(L[tr],y[tr],g[tr],mode) if gain>0 else np.zeros(4)
            a,b=evaluate(L[te],y[te],g[te],t)
            selections.append(dict(model=m,seed=int(s),fold=outer,mode=mode,inner_objective=gain if np.isfinite(gain) else None,inner_candidate_accuracy_delta=delta,fallback=bool(not np.any(t)),**{f'offset{i}':v for i,v in enumerate(t)}))
            for j,r in enumerate(RADII):
                for level in range(0,6):
                    k=np.ones(len(a),bool) if level==0 else y[te]==level
                    rows.append(dict(model=m,seed=s,fold=outer,radius=r,severity=level,n=int(k.sum()),correct=int(a[k].sum()),above=int(b[k,j].sum()),baseline_correct=int(a0[te][k].sum()),baseline_above=int(b0[te][k,j].sum())))
                for customer in np.unique(c[te]):
                    k=c[te]==customer; paired.append(dict(model=m,customer=customer,radius=r,n=int(k.sum()),gain=int(b[k,j].sum()-b0[te][k,j].sum()),accuracy_gain=int(a[k].sum()-a0[te][k].sum())))
        print('[PASS]',m,s,flush=True)
    for p,h in inputs.items():
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h: raise ValueError('input changed')
    out=root/('MS_05D_2D_6G_6F_6_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir()
    ft=pd.DataFrame(rows); ft.to_csv(out/'Crossfit.csv',index=False); pd.DataFrame(selections).to_csv(out/'Selections.csv',index=False)
    ft.groupby(['model','radius','severity'])[['n','correct','above','baseline_correct','baseline_above']].sum().reset_index().to_csv(out/'Tradeoffs.csv',index=False)
    boot=[]
    for (m,r),d in pd.DataFrame(paired).groupby(['model','radius']):
        a=d.groupby('customer')[['n','gain','accuracy_gain']].sum().to_numpy(); b=a[rng.integers(0,len(a),(2000,len(a)))].sum(1); ci=np.quantile(b[:,1:]/b[:,:1],[.025,.975],axis=0); point=a.sum(0); boot.append(dict(model=m,radius=r,gain=point[1]/point[0],accuracy_gain=point[2]/point[0],lo=ci[0,0],hi=ci[1,0],accuracy_lo=ci[0,1],accuracy_hi=ci[1,1]))
    pd.DataFrame(boot).to_csv(out/'Customer_bootstrap.csv',index=False)
    (out/'Report.json').write_text(json.dumps(dict(stage='6F.6',status='EXPLORATORY_COMPLETE',fresh_validation=False,formal_certificate=False,training=False,accuracy_tolerance=.0025,severity_tolerance=.02,search="bounded paired and breakpoint trust-region",bootstrap='conditional on fitted folds; not refit uncertainty',input_files=len(inputs)),indent=2))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}; (out/'Evidence_SHA256.json').write_text(json.dumps(manifest,indent=2))
    zpath=out/'MSAN_6G_6F_6_Review.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p!=zpath:z.write(p,p.name)
    print(zpath,hashlib.sha256(zpath.read_bytes()).hexdigest())
