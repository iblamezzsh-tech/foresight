"""Paired noncircular 24-session bootstrap, identical draw indices for every metric."""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
root=Path(sys.argv[1])
names=("old1","old2","main","branch_legacy","candidate")
a={n:dict(np.load(root/(n+".npz"),allow_pickle=False)) for n in names}
m={n:json.loads((root/(n+".npz.json")).read_text()) for n in names}
for n in names:
    for k in ("symbol","date","target","future_return"):
        assert np.array_equal(a[n][k],a["main"][k]),(n,k)
def equality(x,y):
    p,q=a[x]["p"],a[y]["p"]
    return {"left":x,"right":y,"hex_identical":bool(np.array_equal(p.view("uint64"),q.view("uint64"))),"different_rows":int(np.count_nonzero(p.view("uint64")!=q.view("uint64"))),"max_abs":float(np.max(np.abs(p-q)))}
print("DETERMINISM "+json.dumps([equality(*pair) for pair in (("old1","old2"),("old1","main"),("main","branch_legacy"),("branch_legacy","candidate"))]),flush=True)
y=a["main"]["target"];n=728;s=6
assert len(y)==n*s
series={}
for name in ("branch_legacy","candidate"):
    d=a[name];p=d["p"]
    bins=[]
    for j in range(10):
        mask=(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))
        bins.append({"bin":j,"n":int(mask.sum()),"mean":float(p[mask].mean()) if mask.any() else None,"actual":float(y[mask].mean()) if mask.any() else None})
    print("DEGENERACY "+json.dumps({"name":name,"min":float(p.min()),"median":float(np.median(p)),"max":float(p.max()),"fraction_gt_half":float((p>.5).mean()),"mean":float(p.mean()),"actual":float(y.mean()),"reliability":bins}),flush=True)
    series[name]=(p,d["model_crps"],d["model_coverage"])
# Common comparator matching reported 0.248695 is the candidate's training-only
# constant historical prior. The literal per-symbol trailing 60-session rate
# is separately evaluated, with the same candidate A1 scaled signed atoms.
for name in ("historical","trailing_frequency"):
    d=a["candidate"];series[name]=(d[name],d[name+"_crps"],d[name+"_coverage"])
# Also preserve the original model's own historical prior/atoms, if different.
d=a["branch_legacy"];series["old_own_historical"]=(d["historical"],d["historical_crps"],d["historical_coverage"])
rng=np.random.default_rng(42)
starts=rng.integers(0,n-24+1,size=(10000,int(np.ceil(n/24))))
ids=(starts[:,:,None]+np.arange(24)).reshape(10000,-1)[:,:n]
w=np.zeros((10000,n),dtype=np.int16)
for i,row in enumerate(ids):w[i]=np.bincount(row,minlength=n)
def auc_weighted(p):
    order=np.argsort(p,kind="stable")
    values=p[order];groups=np.cumsum(np.r_[True,values[1:]!=values[:-1]])-1
    pos=y[order].astype(bool);date_idx=order//s
    result=[]
    for weights in w:
        z=weights[date_idx]
        yes=np.bincount(groups,weights=z*pos);no=np.bincount(groups,weights=z*~pos)
        result.append(float(np.dot(yes,np.cumsum(no)-.5*no)/(yes.sum()*no.sum())))
    return np.array(result)
values={};point={}
for name,(p,cr,co) in series.items():
    p=np.clip(p,1e-12,1-1e-12)
    losses=np.stack([(p-y)**2,-np.where(y==1,np.log(p),np.log1p(-p)),cr,co],axis=1)
    date=losses.reshape(n,s,4).mean(axis=1)
    boot=w.astype(float)@date/n
    values[name]=np.column_stack([boot,auc_weighted(p)])
    point[name]=np.r_[date.mean(axis=0),roc_auc_score(y,p)]
comparisons=[("candidate","branch_legacy"),("candidate","historical"),("branch_legacy","historical"),("candidate","trailing_frequency"),("branch_legacy","trailing_frequency"),("branch_legacy","old_own_historical")]
for left,right in comparisons:
    delta=values[left]-values[right]
    bounds=np.quantile(delta,[.025,.975],axis=0)
    print("BOOTSTRAP "+json.dumps({"left":left,"right":right,"metrics":{k:{"delta":float(v),"lo":float(bounds[0,i]),"hi":float(bounds[1,i]),"excludes_zero":bool(bounds[0,i]>0 or bounds[1,i]<0)} for i,(k,v) in enumerate(zip(("brier","log_loss","crps","coverage","auc"),point[left]-point[right]))}}),flush=True)
print("BASELINES "+json.dumps({k:dict(zip(("brier","log_loss","crps","coverage","auc"),v.tolist())) for k,v in point.items()}),flush=True)
