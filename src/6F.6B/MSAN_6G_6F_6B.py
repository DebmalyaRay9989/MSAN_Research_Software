"""6F.3. Frozen diagnostic analysis. Python 3.13, pandas and NumPy. No model execution."""
from pathlib import Path
import sys,hashlib,json,io,zipfile,datetime,os
import numpy as np
import pandas as pd
root=Path(sys.argv[1] if len(sys.argv)>1 else r'E:\MSAN_Research_Development')
def check(ok,label):
    if not ok: raise ValueError(str(label))
def sha(b): return hashlib.sha256(b).hexdigest()
def js(b):return json.loads(b.decode('utf-8-sig'))
inputs={}
def take(path,h):
    b=path.read_bytes()
    check(sha(b)==h.lower(),path)
    inputs[path]=h.lower()
    return b
def load(names,h):
    for name in names:
        for path in root.rglob(name):
            if sha(path.read_bytes())!=h: continue
            with zipfile.ZipFile(io.BytesIO(take(path,h))) as z:
                check(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),name)
                files={k:z.read(k) for k in z.namelist()}
            print('[PASS]',path.name)
            return path.parent,files
    raise FileNotFoundError('No verified copy of '+names[0])
def private(folder,files,manifest,sub,count):
    rows=js(files[manifest])
    check(len(rows)==count,manifest)
    data={}
    for r in rows:
        n=r['file']
        check(Path(n).name==n and n not in data,n)
        p=folder/sub/n
        if not p.is_file():
            hits=[v for v in folder.rglob(n) if v.is_file() and sha(v.read_bytes())==r['sha256'].lower()]
            check(len(hits)==1,n)
            p=hits[0]
        data[n]=take(p,r['sha256'])
    return data
errs={}
def same(a,b,k):
    a,b=np.asarray(a),np.asarray(b)
    check(a.shape==b.shape,(k,a.shape,b.shape))
    error=float(np.max(abs(a-b)))
    check(error<=1e-10,(k,error))
    errs[k]=max(error,errs.get(k,0))
def compute(logits,y,g):
    # One-based levels. A logit exactly zero belongs to the lower class.
    n=len(y)
    check(logits.shape==(n,4) and np.isfinite(logits).all() and np.all(np.diff(logits,axis=1)<0),'ordered logits')
    check(np.isin(y,np.arange(1,6)).all() and np.all(g>1e-12) and np.isfinite(g).all(),'labels or norms')
    pred=1+(logits>0).sum(1)
    signed=np.where(y[:,None]>np.arange(1,5),logits,-logits).min(1)
    x=pd.DataFrame(dict(pred=pred,correct=pred==y,signed_margin=signed,signed_snom=signed/g,
        snom=abs(logits).min(1)/g,gradient=g,under=pred<y,over=pred>y,tie=signed==0))
    i=np.flatnonzero((y>=2)&(y<=4))
    left=logits[i,y[i]-2]
    right=-logits[i,y[i]-1]
    width=left+right
    offset=(left-right)/2
    u=1-2*abs(offset)/width
    cap=width/(2*g[i])
    same(cap*u,signed[i]/g[i],'capacity_times_utilization')
    same(cap-abs(offset)/g[i],signed[i]/g[i],'capacity_minus_offset_cost')
    check(np.array_equal((left>0)&(right>=0),pred[i]==y[i]),'tie convention')
    for name,values in dict(width=width,offset=offset,utilization=u,capacity=cap,
        offset_cost=abs(offset)/g[i],inverse_gradient=1/g[i]).items():x.loc[i,name]=values
    return x
def paired(a,b):
    # Exact symmetric decomposition of (half_width - absolute_offset) * inverse_gradient.
    h=(a.inverse_gradient+b.inverse_gradient)/2
    x=pd.DataFrame(dict(delta=a.signed_snom-b.signed_snom,width_term=(a.width-b.width)*h/2,
        placement_term=(abs(b.offset)-abs(a.offset))*h,
        sensitivity_term=(a.signed_margin+b.signed_margin)*(a.inverse_gradient-b.inverse_gradient)/2))
    same(x.delta,x[['width_term','placement_term','sensitivity_term']].sum(axis=1),'paired_sum')
    return x
def classify(x,r):
    finite=x.capacity.notna()
    stable=x.signed_snom>r
    groups=dict(clean_error=~x.correct,above_radius=x.correct&stable,
        capacity_limited=x.correct&~stable&finite&(x.capacity<=r),
        placement_limited=x.correct&~stable&finite&(x.capacity>r),
        outer_near_boundary=x.correct&~stable&~finite)
    check(np.all(sum(v.astype(int) for v in groups.values())==1),'partition')
    return groups
print('MS-05D.2D.6G.6F.6B | Authenticated adaptive diagnostics')
_, baseline=load(['MSAN_6G_6F_3_Review.zip'],'a95b47ac9278dc108c45235dc4d5789f6e81cef3e2ddbe8b4ed5f82ed9c00eb8')
f2='b6f522e06347636ee4f3ba1bc15e5620bcd2ac98517b365514e9c5815aca50b7'
_,E=load(['MSAN_6G_6F_2_Review.zip','MSAN_6G_6F_2_Extended_Verified.zip'],f2)
check(js(E['Report.json'])['joint_customer_bands'] is True,'6F.2 extended report')
Fdir,F=load(['PRIVATE_MS_05D_2D_6G_6F_1_Review.zip'],'b0f043f2aaf42bf690632f5b852411d59e999d89956836dacb8d9158927b5d70')
Bdir,B=load(['PRIVATE_MS_05D_2D_6G_6B_AOTCA_Review.zip'],'2ebdfce6a6e985801dc10c7a9539fe19e8fbb35459ff3ad114ad52b6ebe49c42')
Rdir,R=load(['PRIVATE_MS_05D_2D_6G_2E_5B_Precision_Review.zip'],'fd8615abb0c7a53577cd56c4165f94b6d505321f9b14d76dd7f9708d0edcd807')
geo=private(Bdir,B,'Private_AOTCA_Manifest.json','PRIVATE_AOTCA',2)
G=pd.read_csv(io.BytesIO(next(v for n,v in geo.items() if 'sample' in n.lower() or 'geometry' in n.lower())),dtype={'customer_id':str},keep_default_na=False,float_precision='round_trip')
check(len(G)==30000 and G.customer_id.nunique()==150,'sample inventory')
P=private(Rdir,R,'Private_Float64_Replay_Manifest.json','PRIVATE_Precision_Replay',20)
W=private(Fdir,F,'Private_Manifest.json','PRIVATE_6F_1',21)
print('[PASS] private inputs')
models=['multi_radius_v2','historical_msan','full_network_control','single_radius_v2']
seeds=[11,23,37,47,59]
radii=[.025,.05,.1,.2]
parts=[];anchor=None
for m in models:
    for seed in seeds:
        tag=m+'_'+str(seed)
        d=G[(G.model==m)&(G.seed==seed)].sort_values('test_position').reset_index(drop=True)
        ids=d[['dataset_position','true_severity','customer_id']].copy()
        if anchor is None:anchor=ids
        check(ids.equals(anchor) and ids.dataset_position.nunique()==1500 and np.array_equal(d.test_position,np.arange(1500)),tag)
        with np.load(io.BytesIO(P[tag+'_Float64_Replay.npz']),allow_pickle=False) as p,np.load(io.BytesIO(W[tag+'.npz']),allow_pickle=False) as w:
            for k in ['test_position','dataset_position','true_severity']:check(np.array_equal(p[k],d[k]),tag+k)
            check(np.array_equal(w['dataset_position'],d.dataset_position),tag)
            x=compute(p['ordinal_logits_float64'],d.true_severity.to_numpy(int),d.total_gradient_norm.to_numpy(float))
            check(np.array_equal(x.pred,d.predicted_severity),tag+' replay')
            same(x.snom,w['learned_snom'],'6F1_snom')
            same(x.signed_margin,d.signed_true_margin,'6B_margin')
            same(x.signed_snom,d.signed_snom,'6B_signed_snom')
            for j in range(4): x['logit'+str(j)]=p['ordinal_logits_float64'][:,j]
            x['upper']=w['learned_upper']
            check((x.upper>0).all() and ((x.upper<=.2)|np.isposinf(x.upper)).all(),tag+' upper')
        for level in (2,3,4):
            widths=x.loc[d.true_severity==level,'width']
            check(widths.max()-widths.min()<1e-10,'width consistency')
        parts.append(pd.concat([d[['model','seed','dataset_position','true_severity','customer_id']],x],axis=1))
        print('[PASS]',tag)
data=pd.concat(parts,ignore_index=True)
mid=data[data.capacity.notna()]
check(len(mid)==9320 and mid.correct.sum()==5660,'intermediate level counts')

_, previous=load(["MSAN_6G_6F_4_Review.zip"],"fe9a0e73dd99d50df4db02eedf343144eb25d8421086cff27a85cb3a5d1fa632")
_, prior=load(["MSAN_6G_6F_5_Review.zip"],"ee5cc40bfb2daa022fd95a2b625bf5540c7bfa747a8bf6ba4d7b550c2763409c")
_, latest=load(["MSAN_6G_6F_6_Review.zip"],"5d78a030805e1a77542cb0a438522cae80e13e2a64c97da718205085f04bd348")
from hapo import run
run(data,root,inputs)
