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
print('MS-05D.2D.6G.6F.3 | Threshold capacity and placement')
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
profile=[];partitions=[]
for pooled in (True,False):
    frame=data.assign(seed=0) if pooled else data
    for (m,s,t),d in frame.groupby(['model','seed','true_severity']):
        key=dict(model=m,seed=s,severity=t,records=len(d),customers=d.customer_id.nunique())
        row=dict(**key,correct=int(d.correct.sum()),accuracy=d.correct.mean(),under=int(d.under.sum()),over=int(d.over.sum()))
        for k in ['gradient','signed_snom','capacity','width','utilization','offset_cost']:
            row[k+'_median']=d[k].median() if d[k].notna().any() else np.nan
        profile.append(row)
        for r in radii:
            groups=classify(d,r)
            partitions.append(dict(**key,radius=r,**{k:int(v.sum()) for k,v in groups.items()},
                witnessed=int((d.upper<=r).sum()),witnessed_correct=int(((d.upper<=r)&d.correct).sum()),
                linear_disagreements=int(((d.upper<=r)!=(d.snom<=r)).sum())))
partition=pd.DataFrame(partitions)
old=pd.read_csv(io.BytesIO(F['Boundary_Profiles.csv'])).query("condition=='learned' and true_severity>0").rename(columns={'true_severity':'severity'})
joined=partition.merge(old,on=['model','severity','seed','radius','records','customers'],validate='one_to_one')
check(len(joined)==len(partition)==480,'6F1 linkage')
same(joined.witnessed/joined.records,joined.search_rate,'witness_rate')
key=['seed','dataset_position','true_severity','customer_id']
def index(m):return mid[mid.model==m].set_index(key).sort_index()
a=index(models[0]); rows=[]
for m in models[1:]:
    b=index(m)
    check(a.index.equals(b.index),'paired alignment')
    rows.append(paired(a,b).reset_index().assign(comparator=m))
pairs=pd.concat(rows,ignore_index=True)
check(len(pairs)==6990,'paired records')
def means(df):
    return df.groupby(['comparator','seed','true_severity'])[['delta','width_term','placement_term','sensitivity_term']].mean().reset_index()
pairtable=pd.concat([means(pairs),means(pairs.assign(seed=0))],ignore_index=True)
for p,h in inputs.items():check(sha(p.read_bytes())==h,'input changed '+str(p))
out=root/('MS_05D_2D_6G_6F_3_Capacity_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir()
pd.DataFrame(profile).to_csv(out/'Geometry.csv',index=False)
partition.to_csv(out/'Radius_partition.csv',index=False)
pairtable.to_csv(out/'Paired_components.csv',index=False)
totals=partition.query('seed==0').groupby(['severity','radius'])[['records','clean_error','capacity_limited','placement_limited','above_radius','outer_near_boundary','witnessed','witnessed_correct','linear_disagreements']].sum()
totals.to_csv(out/'Totals.csv')
print(totals.to_string())
report=dict(stage='MS-05D.2D.6G.6F.3',status='CAPACITY_ANALYSIS_COMPLETE',input_files_rechecked=len(inputs),sample_rows=len(data),
 finite_rows=len(mid),correct_finite=int(mid.correct.sum()),paired_rows=len(pairs),profile_rows=len(profile),partition_rows=len(partition),
 max_errors=errs,formal_certificate=False,training=False,checkpoint_replay=False,aggregate_only_output=True,
 source_archives={p.name:h for p,h in inputs.items() if p.suffix=='.zip'})
(out/'Report.json').write_text(json.dumps(report,indent=2))
(out/'Methods.txt').write_text("""Historical exploratory diagnostics on fixed seeds. Seed 0 pools seeds. Repeated invoices are not independent.
For true levels 2-4, let W be the adjacent threshold width, D the absolute score distance to the region midpoint, G the saved local score gradient norm. Capacity C=W/(2G), utilization U=1-2D/W. Signed normalized true margin = C U = C-D/G. This is a local linear diagnostic holding G fixed. No simulated retraining or causal attribution.
Partition each radius r. First separate clean errors. For correct predictions, signed margin/G > r is above_radius. Otherwise C <= r is capacity_limited (centering alone cannot exceed r at this G), and C > r is placement_limited. Levels 1 and 5 have one finite boundary only. Their capacity fields are blank. Ties use strict positive logits. Witness counts use 6F.1 saved upper endpoints, including a separate count among correct decisions.
Paired terms are multi_radius_v2 minus comparator. Split the change in (W/2-D)*(1/G) symmetrically between changes in signed margin and inverse gradient, then split margin into W/2 and -D. Terms add exactly in real arithmetic. Signed terms can cancel. No claim of practical equivalence, population inference, global robustness or fresh holdout validation.
""",encoding='utf8')
(out/'MSAN_6G_6F_3.py').write_bytes(Path(__file__).read_bytes())
manifest={p.name:sha(p.read_bytes()) for p in out.iterdir()}
(out/'Evidence_SHA256.json').write_text(json.dumps(manifest,indent=2))
dest=out/'MSAN_6G_6F_3_Review.zip'
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
    for n in list(manifest)+['Evidence_SHA256.json']:z.write(out/n,n)
with zipfile.ZipFile(dest) as z:check(z.testzip() is None and all(sha(z.read(n))==h for n,h in manifest.items()),'ZIP readback')
print(report,dest,sha(dest.read_bytes()),sep='\n')
if os.name=='nt':os.startfile(str(out))
