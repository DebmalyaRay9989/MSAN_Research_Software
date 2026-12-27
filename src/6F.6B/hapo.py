import numpy as np
import pandas as pd
import hashlib,json,datetime,zipfile
import adaptive,acpo
RADII=acpo.RADII
evaluate=acpo.evaluate

def stats(L,y,g,t):
    a,b=evaluate(L,y,g,t); a0,b0=evaluate(L,y,g,np.zeros(4))
    return vector(a,b,y,a0,b0,abs(1+(L+t>0).sum(1)-y),abs(1+(L>0).sum(1)-y))

def vector(a,b,y,a0,b0,e,e0):
    da,rg,sg,ag=acpo.metrics(a,b,y,a0,b0)
    return np.array([da,rg.mean(),sg.mean(),sg.min(),rg.min(),-np.mean(e-e0),ag.min()])

def feasible(v):
    return v[0]>=-.0025-1e-12 and v[6]>=-.01-1e-12 and v[5]>=-1e-12

def pareto(v):
    v=np.asarray(v); return np.array([not np.any(np.all(v>=x-1e-12,axis=1)&np.any(v>x+1e-12,axis=1)) for x in v])

def score(v): return .55*v[1]+.25*v[2]+.1*v[3]+.1*v[4]+.05*v[5]

def fit(L,y,g,mode):
    if mode<2:return adaptive.search(L,y,g,mode)
    if mode<5:return acpo.search(L,y,g,mode-2)
    candidates=[np.zeros(4)]+[adaptive.search(L,y,g,i) for i in range(2)]+[acpo.search(L,y,g,i) for i in range(3)]
    gaps=np.min(-np.diff(L,axis=1),axis=0); scale=np.median(L[:,0]-L[:,3]); best=np.zeros(4); bv=stats(L,y,g,best)
    for t in candidates:
        v=stats(L,y,g,t)
        if feasible(v) and score(v)>score(bv):best,bv=t,v
    for step in scale*np.array([.05,.025,.0125]):
        for direction in list(np.eye(4))+[np.eye(4)[i]-np.eye(4)[i+1] for i in range(3)]:
            for sign in (-1,1):
                t=best+sign*step*direction
                if np.any(np.diff(t)>=.99*gaps) or np.max(abs(t))>scale*.5:continue
                v=stats(L,y,g,t)
                if feasible(v) and score(v)>score(bv):best,bv=t,v
    return best

def run(data,root,inputs):
    rng=np.random.default_rng(20261226); customers=sorted(data.customer_id.unique()); assignment={c:i%5 for i,c in enumerate(rng.permutation(customers))}
    rows=[]; paired=[]; selections=[]
    for (m,s),d in data.groupby(['model','seed']):
        L=d[['logit'+str(j) for j in range(4)]].to_numpy(); y=d.true_severity.to_numpy(); g=d.gradient.to_numpy(); c=d.customer_id.to_numpy(); f=np.array([assignment[x] for x in c]); a0,b0=evaluate(L,y,g,np.zeros(4))
        for outer in range(5):
            tr=f!=outer; te=~tr; candidates=[]
            for mode in range(6):
                aa=[]; bb=[]; base=[]; baseb=[]; yy=[]; ee=[]; ee0=[]
                for inner in range(5):
                    if inner==outer: continue
                    train=tr&(f!=inner); val=f==inner
                    t=fit(L[train],y[train],g[train],mode)
                    a,b=evaluate(L[val],y[val],g[val],t)
                    aa.extend(a); bb.extend(b); base.extend(a0[val]); baseb.extend(b0[val]); yy.extend(y[val]); ee.extend(abs(1+(L[val]+t>0).sum(1)-y[val])); ee0.extend(abs(1+(L[val]>0).sum(1)-y[val]))
                v=vector(*map(np.asarray,(aa,bb,yy,base,baseb,ee,ee0)))
                candidates.append(v)
            eligible=[i for i,v in enumerate(candidates) if feasible(v) and score(v)>0]
            front=[i for i,k in zip(eligible,pareto([candidates[i] for i in eligible])) if k] if eligible else []
            mode=max(front,key=lambda i:score(candidates[i])) if front else -1
            t=fit(L[tr],y[tr],g[tr],mode) if mode>=0 else np.zeros(4)
            reason='selected' if mode>=0 else 'no_feasible_positive_inner_candidate'
            if not feasible(stats(L[tr],y[tr],g[tr],t)):
                t=np.zeros(4); reason='refit_constraint_failure'
            a,b=evaluate(L[te],y[te],g[te],t)
            for i,v in enumerate(candidates):
                selections.append(dict(model=m,seed=int(s),fold=outer,mode=i,chosen=i==mode,pareto=i in front,feasible=feasible(v),inner_score=score(v),inner_accuracy_delta=v[0],inner_micro=v[1],inner_macro=v[2],inner_worst_severity=v[3],inner_worst_radius=v[4],inner_ordinal_improvement=v[5],inner_min_class_accuracy=v[6],fallback=bool(not np.any(t)),reason=reason,**{f'offset{j}':x for j,x in enumerate(t)}))
            for j,r in enumerate(RADII):
                for level in range(0,6):
                    k=np.ones(len(a),bool) if level==0 else y[te]==level
                    rows.append(dict(model=m,seed=s,fold=outer,radius=r,severity=level,n=int(k.sum()),correct=int(a[k].sum()),above=int(b[k,j].sum()),baseline_correct=int(a0[te][k].sum()),baseline_above=int(b0[te][k,j].sum())))
                for customer in np.unique(c[te]):
                    k=c[te]==customer; paired.append(dict(model=m,customer=customer,radius=r,n=int(k.sum()),gain=int(b[k,j].sum()-b0[te][k,j].sum()),accuracy_gain=int(a[k].sum()-a0[te][k].sum())))
        print('[PASS]',m,s,flush=True)
    for p,h in inputs.items():
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h: raise ValueError('input changed')
    out=root/('MS_05D_2D_6G_6F_6B_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir()
    ft=pd.DataFrame(rows); ft.to_csv(out/'Crossfit.csv',index=False); pd.DataFrame(selections).to_csv(out/'Selections.csv',index=False)
    ft.groupby(['model','radius','severity'])[['n','correct','above','baseline_correct','baseline_above']].sum().reset_index().to_csv(out/'Tradeoffs.csv',index=False)
    boot=[]
    for (m,r),d in pd.DataFrame(paired).groupby(['model','radius']):
        a=d.groupby('customer')[['n','gain','accuracy_gain']].sum().to_numpy(); b=a[rng.integers(0,len(a),(2000,len(a)))].sum(1); ci=np.quantile(b[:,1:]/b[:,:1],[.025,.975],axis=0); point=a.sum(0); boot.append(dict(model=m,radius=r,gain=point[1]/point[0],accuracy_gain=point[2]/point[0],lo=ci[0,0],hi=ci[1,0],accuracy_lo=ci[0,1],accuracy_hi=ci[1,1]))
    pd.DataFrame(boot).to_csv(out/'Customer_bootstrap.csv',index=False)
    (out/'Report.json').write_text(json.dumps(dict(stage='6F.6B',status='EXPLORATORY_COMPLETE',fresh_validation=False,formal_certificate=False,training=False,accuracy_tolerance=.0025,severity_tolerance=.01,search="six hybrid candidate policies; finite Pareto screening; ordinal MAE constraint",bootstrap='conditional on fitted folds; not refit uncertainty',input_files=len(inputs)),indent=2))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}; (out/'Evidence_SHA256.json').write_text(json.dumps(manifest,indent=2))
    zpath=out/'MSAN_6G_6F_6B_Review.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p!=zpath:z.write(p,p.name)
    print(zpath,hashlib.sha256(zpath.read_bytes()).hexdigest())
