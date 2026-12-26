"""ATML Phases 5 and 6: offline binary analysis and continuous score audit. Final test is deliberately not opened."""
from pathlib import Path
import hashlib, json, time, zipfile, tempfile, gc, shutil, os
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, t as student_t
from threadpoolctl import threadpool_limits

COUNTS={'train':160000,'development':57600,'transfer':38400,'test':253248}
SPLITS=('development','train','transfer')  # learn orientations before other splits
REG_SHA='990f566fd98bc8cc93dff69f209348b0820e4c9bc73172dfd56041d414381e9c'
P1_SHA='aad857a08fe615aa1bb4a53e3f09444c4c632358a07c86ab9a018f38a77a66ec'
P2_SHA='18966e44949da602f0b136fe5b7054f683928f259b68d813c7417bb90e95748f'
P4_SHA='a4c7641e925a9205c5bd79e9a6d2da9542c09d14f377b9c56fe11d19337fa3e5'
BASE_SHA='25c881413c701dad0cb60fbe87f902139f8eb6f75b396e1b3e9c7477d458b85d'
FILES=('primary_features.parquet','extended_features.parquet','metadata.parquet')
FIELDS=['key','question_id','family_id','split','seed','attempt','correct','canonical','confidence','invalid']
BUDGETS=(1,2,4,8,16,32,64)
N_MAIN=32
def ck(ok,msg):
    if not ok: raise ValueError(msg)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,obj):
    p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    os.replace(tmp,p)
def locate(report):
    if report: return Path(report)
    found=list(Path('/kaggle/input').rglob('phase_04_report.json'))
    ck(len(found)==1,f'Expected exactly one phase_04_report.json, found: {found}. Supply explicit PHASE4_REPORT.')
    return found[0]
def inputs(report):
    p=locate(report); ck(digest(p)==P4_SHA,'Phase 4 report differs from the original reviewed production run. Use the unmodified original report.'); r=load(p); base=p.parent
    ck(r['status']=='COMPLETE' and r['counts']==COUNTS and r['trajectories']==509248,'Phase 4 production incomplete')
    ck(r['primary_features']==119 and r['total_features']==3357 and r['representations']==181,'Feature count mismatch')
    cfg=r['config']
    ck(cfg['phase1_report_sha256']==P1_SHA and cfg['phase2_report_sha256']==P2_SHA,'Phase 1/2 provenance mismatch')
    ck(cfg['bases_sha256']==BASE_SHA,'Phase 2 basis provenance mismatch')
    ck(r['provenance']['bases_sha256']==BASE_SHA,'Phase 4 basis provenance mismatch')
    ck(r['missing_summary']['columns_with_missing']==0 and r['missing_summary']['all_missing_columns']==0,'Unexpected missing feature summary')
    rp=base/'feature_registry.json'
    ck(digest(rp)==cfg['registry_sha256']==REG_SHA,'Registry mismatch')
    reg=load(rp);cols=reg['feature_columns']; primary=reg['primary_columns']; ext=[x for x in cols if x not in set(primary)]
    ck(len(cols)==len(set(cols))==3357 and len(primary)==119,'Invalid registry')
    entries=r['shards']; ck(len(entries)==len({e['path'] for e in entries})==107,'Invalid shard count')
    totals=Counter(); by={s:[] for s in COUNTS}
    for e in entries:
        e['path']=e['path'].replace(chr(92),'/')
        if e['path'].startswith('test/'):
            totals['test']+=e['rows']
            continue
        d=base/e['path']; mp=d/'manifest.json'
        ck(mp.is_file() and digest(mp)==e['manifest_sha256'],f'Manifest hash: {d}')
        m=load(mp); s=e['path'].split('/')[0]
        ck(s in SPLITS and m['complete'] and m['config']==cfg and m['rows']==e['rows'],f'Shard manifest: {d}')
        ck(all((d/f).is_file() for f in FILES),f'Missing output: {d}')
        totals[s]+=m['rows']; by[s].append((e,d,m))
    ck(dict(totals)==COUNTS,'Input count mismatch')
    print('Verified non-test Phase 4 manifests. Test metadata and feature values will not be opened.',flush=True)
    return p,r,reg,by,ext

def auc_rows(x,y,mask=None):
    """Midranks independently in each candidate pool, NaN if one class absent."""
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=bool)
    ok=np.isfinite(x)
    if mask is not None:ok &= mask
    a=(ok&y).sum(1); b=(ok&~y).sum(1)
    ranks=rankdata(np.where(ok,x,np.inf),axis=1,method='average')
    u=np.where(ok&y,ranks,0).sum(1)-a*(a+1)/2
    return np.divide(u,a*b,out=np.full(len(x),np.nan),where=(a*b)>0)
def pooled_auc(x,y):
    return float(auc_rows(x.reshape(1,-1),y.reshape(1,-1))[0])
def mean(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan
def describe(x):
    x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,mean=np.nan,sd=np.nan,q25=np.nan,median=np.nan,q75=np.nan)
    q=np.quantile(x,[.25,.5,.75])
    return dict(n=len(x),mean=float(x.mean(dtype=np.float64)),sd=float(x.std(ddof=1,dtype=np.float64)) if len(x)>1 else np.nan,q25=q[0],median=q[1],q75=q[2])
def effect(pos,neg):
    a,b=pos['n'],neg['n']
    if a<2 or b<2:return np.nan
    s=np.sqrt(((a-1)*pos['sd']**2+(b-1)*neg['sd']**2)/(a+b-2))
    return (pos['mean']-neg['mean'])/s if s>0 else np.nan
def adjust(p,method):
    p=np.asarray(p,float); result=np.full(p.shape,np.nan); i=np.flatnonzero(np.isfinite(p))
    if not len(i):return result
    ix=i[np.argsort(p[i])]; a=p[ix]; m=len(p); k=np.arange(1,len(ix)+1)
    if method=='holm': z=np.maximum.accumulate(a*(m-k+1))
    else:
        z=a*m/k
        if method=='by':z*=np.sum(1/np.arange(1,m+1))
        z=np.minimum.accumulate(z[::-1])[::-1]
    result[ix]=np.minimum(z,1);return result

class Groups:
    def __init__(self,df,n,boot,seed=4310):
        self.n=n; self.df=df
        ck(len(df)%n==0,'Incomplete pool')
        self.y=df.correct.to_numpy(dtype=bool).reshape(-1,n)
        self.canon=df.canonical.fillna('').astype(str).to_numpy().reshape(-1,n)
        self.conf=df.confidence.to_numpy(dtype=float).reshape(-1,n)
        self.invalid=df.invalid.to_numpy(dtype=bool).reshape(-1,n)
        self.q=df.question_id.astype(str).to_numpy().reshape(-1,n)
        self.r=df.seed.to_numpy().reshape(-1,n)
        self.family=df.family_id.to_numpy().reshape(-1,n)
        ck(np.all(self.q==self.q[:,:1]) and np.all(self.r==self.r[:,:1]),'Noncontiguous pool')
        ck(np.all(df.attempt.to_numpy().reshape(-1,n)==np.arange(n)),'Attempt order')
        self.qids,self.qi=np.unique(self.q[:,0],return_inverse=True); self.seeds=self.r[:,0]
        ck(len(set(zip(self.q[:,0],self.seeds)))==len(self.y),'Repeated pool')
        fq={}
        for q,f in zip(self.q[:,0],self.family[:,0]):
            fam='q:'+q if pd.isna(f) or str(f).strip()=='' else 'f:'+str(f)
            ck(q not in fq or fq[q]==fam,'Inconsistent family id')
            fq[q]=fam
        _,self.ci=np.unique([fq[q] for q in self.qids],return_inverse=True)
        self.nc=int(self.ci.max()+1); self.nq=len(self.qids)
        self.boot=boot
        self.weights=None
        if boot:
            rng=np.random.default_rng(seed)
            # Each replicate samples entire families, preserving all questions and seeds.
            self.weights=rng.multinomial(self.nc,np.full(self.nc,1/self.nc),size=boot).astype(np.float32)
        self.bases={b:self.baselines(b) for b in BUDGETS if b<=n}
    def qmean(self,g):
        finite=np.isfinite(g)
        sums=np.bincount(self.qi[finite],weights=np.asarray(g)[finite],minlength=self.nq)
        nums=np.bincount(self.qi[finite],minlength=self.nq)
        return np.divide(sums,nums,out=np.full(self.nq,np.nan),where=nums>0)
    def macro(self,g):return mean(self.qmean(g))
    def stats(self,g,ci=False,null=0.0):
        q=self.qmean(np.asarray(g,float)); valid=np.isfinite(q); n=int(valid.sum())
        if not n:return dict(mean=np.nan,lo=np.nan,hi=np.nan,p=np.nan,questions=0,clusters=0)
        sums=np.bincount(self.ci[valid],weights=q[valid],minlength=self.nc)
        cnt=np.bincount(self.ci[valid],minlength=self.nc)
        k=int((cnt>0).sum()); mu=float(sums.sum()/n)
        p=np.nan
        if k>1:
            se=np.sqrt(k/(k-1)*np.sum((sums-mu*cnt)**2))/n
            if se>0:p=float(2*student_t.sf(abs((mu-null)/se),k-1))
            elif mu==null:p=1.0
            # No variance and distinct null: leave p undefined, not artificial zero.
        lo=hi=np.nan
        if ci and self.weights is not None:
            den=self.weights@cnt.astype(np.float32)
            num=self.weights@sums.astype(np.float32)
            z=np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
            if np.isfinite(z).any():lo,hi=np.nanquantile(z,[.025,.975])
        return dict(mean=mu,lo=float(lo),hi=float(hi),p=p,questions=n,clusters=k)
    def baselines(self,b):
        y=self.y[:,:b]; conf=self.conf[:,:b]; canon=self.canon[:,:b]
        votes=np.zeros(len(y),bool)
        for i in range(len(y)):
            valid=~self.invalid[i,:b] & (canon[i]!='')
            freq=Counter(canon[i,valid])
            if freq:
                highest=max(freq.values())
                j=next(j for j in range(b) if valid[j] and freq[canon[i,j]]==highest)
            else:j=0
            votes[i]=y[i,j]
        c=np.argmax(np.where(np.isfinite(conf),conf,-np.inf),axis=1)
        return dict(first=y[:,0],random=y.mean(1),majority=votes,confidence=y[np.arange(len(y)),c],oracle=y.any(1))
    def selected(self,x,b,sign):
        v=x[:,:b]*sign
        good=np.isfinite(v)
        j=np.argmax(np.where(good,v,-np.inf),axis=1)
        return self.y[np.arange(len(x)),j],~good.any(1)

def read_split(entries,split,reg,ext,work,pilot):
    """One pass over each shard, then feature-major disk memmap. Test not passed in."""
    cols=reg['feature_columns']; primary=reg['primary_columns']; loc={c:i for i,c in enumerate(cols)}
    n=32 if split=='train' else 64
    chosen=[z for z in entries if not pilot or z[0]['path'].endswith('shard_000')]
    sizes=[min(e['rows'],(8 if split=='train' else 4)*n) if pilot else e['rows'] for e,d,m in chosen]
    total=sum(sizes); ck(total>0,'No rows')
    path=work/f'{split}_temp.npy'
    mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(cols),total))
    df=[]; start=0
    for (e,d,m),size in zip(chosen,sizes):
        for f in FILES:ck(digest(d/f)==m['sha256'][f],f'Checksum mismatch: {d/f}')
        meta=pq.read_table(d/FILES[2],columns=FIELDS).slice(0,size).to_pandas()
        ck(len(meta)==size and (meta.split==split).all(),'Metadata row count/split')
        ck(not meta[['key','question_id','seed','attempt','correct','invalid']].isna().any().any(),'Missing identity/label')
        expected=[f'{s}/{r}/{q}/{a}' for s,r,q,a in zip(meta.split,meta.seed,meta.question_id,meta.attempt)]
        ck(meta.key.tolist()==expected,'Metadata key format')
        for f,names in [(FILES[0],primary),(FILES[1],ext)]:
            pf=pq.ParquetFile(d/f)
            ck(pf.metadata.num_rows==e['rows'] and pf.schema_arrow.names==['key']+names,'Feature schema')
            # Read one shard at a time, not a 509k x 3357 in-memory matrix.
            tab=pf.read().slice(0,size)
            ck(tab['key'].to_pylist()==expected,'Feature/metadata key disagreement')
            for c in names:
                v=tab[c].to_numpy(zero_copy_only=False)
                ck(v.dtype==np.float32 and np.isfinite(v).all(),f'Invalid or missing feature {c}: inconsistent with reviewed Phase 4 output')
                mm[loc[c],start:start+size]=v
            del tab
        df.append(meta);start+=size
    mm.flush(); data=pd.concat(df,ignore_index=True)
    ck(data.key.is_unique and start==total,'Duplicate row key')
    if not pilot:ck(total==COUNTS[split],'Split count mismatch')
    return mm,data,path

def prefixed(stats,prefix):return {prefix+k:v for k,v in stats.items()}
def selection_row(g,x,b,sign):
    y,fallback=g.selected(x,b,sign); a=g.bases[b]
    acc=g.macro(y); maj=g.macro(a['majority']); ora=g.macro(a['oracle'])
    row=dict(n=b,accuracy=acc,majority=maj,confidence=g.macro(a['confidence']),first=g.macro(a['first']),random=g.macro(a['random']),oracle=ora,
        gain_vs_majority=acc-maj,headroom=(acc-maj)/(ora-maj) if ora>maj else np.nan,
        rescue=int((y&~a['majority']).sum()),damage=int((~y&a['majority']).sum()),
        rescue_rate=g.macro(y&~a['majority']),damage_rate=g.macro(~y&a['majority']),fallback_rate=g.macro(fallback))
    target=g.y[:,:b]; mixed=target.any(1)&~target.all(1)
    row["mixed_accuracy"]=g.macro(np.where(mixed,y,np.nan))
    for seed in sorted(set(g.seeds)):
        row[f'seed_{seed}_accuracy']=mean(y[g.seeds==seed])
    return row
def feature_eval(g,v,name,sign,primary,split):
    x=v.reshape(-1,g.n); a=x[:,:N_MAIN]; y=g.y[:,:N_MAIN]
    raw=auc_rows(a,y); raw_mean=g.macro(raw)
    if sign is None:sign=1 if np.isfinite(raw_mean) and raw_mean>=.5 else -1 if np.isfinite(raw_mean) else 0
    # No development orientation: retain raw descriptives; report no directional claim.
    orient=raw if sign==1 else 1-raw if sign==-1 else np.full_like(raw,np.nan)
    pos=describe(x[g.y]); neg=describe(x[~g.y]); pa=pooled_auc(x.ravel(),g.y.ravel())
    match=pa if g.n==N_MAIN else pooled_auc(a.ravel(),y.ravel())
    row=dict(split=split,feature=name,primary=primary,sign=sign,raw_within=raw_mean,raw_pooled=pa,raw_pooled_n32=match,
       oriented_pooled=pa if sign==1 else 1-pa if sign==-1 else np.nan,cohen_d=effect(pos,neg),
       missing_fraction=float(np.isnan(x).mean()),mixed_pools=int((y.any(1)&~y.all(1)).sum()),
       eligible_pools=int(np.isfinite(raw).sum()),all_correct_pools=int(y.all(1).sum()),all_wrong_pools=int((~y.any(1)).sum()))
    row.update(prefixed(pos,'correct_'));row.update(prefixed(neg,'incorrect_'))
    row.update(prefixed(g.stats(orient,ci=primary,null=.5),'within_'))
    # Also full budget for descriptive comparison, fixed direction.
    full=auc_rows(x,g.y) if g.n!=N_MAIN else raw
    row['within_full_budget']=g.macro(full if sign==1 else 1-full if sign==-1 else np.full_like(full,np.nan))
    for seed in sorted(set(g.seeds)):
        row[f'seed_{seed}_within']=mean(orient[g.seeds==seed])
    row['seed_sd']=float(np.std([row[f'seed_{s}_within'] for s in sorted(set(g.seeds))],ddof=1)) if len(set(g.seeds))>1 else np.nan
    select=[]
    if sign:
        for b in g.bases:
            s=selection_row(g,x,b,sign); s.update(split=split,feature=name,primary=primary,sign=sign)
            if b==N_MAIN:
                chosen,_=g.selected(x,b,sign)
                # Paired selection comparison with majority.
                s.update(prefixed(g.stats(chosen.astype(float)-g.bases[b]['majority'].astype(float),ci=primary),'delta_'))
            select.append(s)
    return row,select,sign

def pair_specs(reg):
    cols=set(reg['feature_columns']); pairs=[]
    reps=[('S1','S0'),('S2','S1'),('S3','S0'),('S1','S4'),('S2','S5'),('S5','S4'),('S6','S0'),
          ('S1','pca_k63'),('S1','complement_rankmatched_k63'),('S1','complement_k63')]+[('S1',f'random{i}_k63') for i in range(3)]
    for a,b in reps:
        for c in reg['primary_columns']:
            if not c.startswith(a+'__'):continue
            other=b+'__'+c.split('__',1)[1]
            if other in cols:pairs.append((c,other))
    return pairs

def paired(g,mm,reg,signs,split):
    ix={c:i for i,c in enumerate(reg['feature_columns'])}; rows=[]
    for a,b in pair_specs(reg):
        sa,sb=signs[a],signs[b]
        if not sa or not sb:continue
        x=mm[ix[a]].reshape(-1,g.n);z=mm[ix[b]].reshape(-1,g.n)
        xx=x[:,:N_MAIN]*sa;zz=z[:,:N_MAIN]*sb; y=g.y[:,:N_MAIN]
        common=np.isfinite(xx)&np.isfinite(zz)
        ax=auc_rows(xx,y,common);az=auc_rows(zz,y,common)
        aa,_=g.selected(x,N_MAIN,sa);ab,_=g.selected(z,N_MAIN,sb)
        r=dict(split=split,a=a,b=b,matched_pools=int(np.isfinite(ax-az).sum()),matched_candidate_fraction=float(common.mean()))
        r.update(prefixed(g.stats(ax-az,ci=True),'auc_delta_'))
        r.update(prefixed(g.stats(aa.astype(float)-ab.astype(float),ci=True),'accuracy_delta_'))
        rows.append(r)
    return rows

def corrections(f,col,primary=None):
    if len(f)==0:return
    for method in ('bh','by'):
        f[col+'_'+method]=adjust(f[col],method)
    if primary is None:f[col+'_holm']=adjust(f[col],'holm')
    else:
        f[col+'_holm']=np.nan
        f.loc[primary,col+'_holm']=adjust(f.loc[primary,col],'holm')

def histograms(mm,g,reg,out,split):
    # One common set of bin edges per feature, both classes; all 3357 saved.
    rows=[]; y=g.y.ravel()
    for i,c in enumerate(reg['feature_columns']):
        x=mm[i]; finite=np.isfinite(x)
        if not finite.any(): continue
        lo=float(x[finite].min());hi=float(x[finite].max())
        if lo==hi:lo-=max(abs(lo)*1e-6,1e-6);hi+=max(abs(hi)*1e-6,1e-6)
        edges=np.linspace(lo,hi,31,dtype=float)
        a,_=np.histogram(x[finite&y],bins=edges);b,_=np.histogram(x[finite&~y],bins=edges)
        rows.extend((split,c,float(edges[k]),float(edges[k+1]),int(a[k]),int(b[k])) for k in range(30))
    pd.DataFrame(rows,columns=['split','feature','left','right','correct','incorrect']).to_parquet(out,index=False)

def self_checks():
    y=np.array([[1,1,0,0],[1,1,0,0],[1,1,1,1]],bool)
    x=np.array([[.9,.6,.7,.3],[.9,.6,.7,np.nan],[1,2,3,4]])
    np.testing.assert_allclose(auc_rows(x,y),[.75,.5,np.nan],equal_nan=True)
    np.testing.assert_allclose(auc_rows(-x,y),1-auc_rows(x,y),equal_nan=True)
    ck(pooled_auc(np.array([8]*9+[9]+[1]+[2]*9),np.array([1]*9+[0,1]+[0]*9,bool))==.81,'Pooled counterexample')
    np.testing.assert_allclose(auc_rows(np.array([[1.,1.]]),np.array([[True,False]])),[.5])
    np.testing.assert_allclose(adjust([.002,.008,.025,.06,.15],'bh'),[.01,.02,.0416666666667,.075,.15])
    np.testing.assert_allclose(adjust([.002,.008,.025,.06,.15],'holm'),[.01,.032,.075,.12,.15])
    df=pd.DataFrame(dict(question_id=['a']*4+['b']*2,family_id=['F']*4+['G']*2,seed=[0,0,1,1,0,0],attempt=[0,1]*3,
        correct=[True,False,False,True,False,True],canonical=['x','y','y','x','y','x'],confidence=[.4,.5]*3,invalid=False))
    g=Groups(df,2,20)
    ck(g.macro(np.array([1.,0.,1.]))==.75,'Question weighting')
    ck(g.selected(np.array([[1.,1.],[np.nan,np.nan],[0.,1.]]),2,1)[0].tolist()==[True,False,True],'Tie/fallback')
    ck(g.bases[2]['majority'].tolist()==[True,False,False],'Majority tie')
    print('Synthetic checks passed: AUROC, ties, missing values, pooled confounding, adjustments, macro averaging, selection.',flush=True)

def binary(validated,mode,bootstrap,output):
    ck(mode in ('pilot','production'),'mode must be pilot or production');pilot=mode=='pilot'
    start=time.monotonic()
    p,r,reg,by,ext=validated
    root=Path(output or f'/kaggle/working/phase_05_{mode}')
    root.mkdir(parents=True,exist_ok=True)
    # Only direct artifacts in root; temporary matrices removed at exit.
    outreport=root/'phase_05_report.json'
    info=dict(status='STARTED',mode=mode,phase4_report_sha256=digest(p),registry_sha256=REG_SHA,main_budget=N_MAIN,
        feature_count=len(reg['feature_columns']),bootstrap=100 if pilot else bootstrap,test_opened=False,
        correction='BY/BH all features; Holm primary family and paired comparisons per split/endpoint; exploratory on development; matched N=32',
        uncertainty='family-cluster t approximation and percentile bootstrap; conditional on fixed calibration')
    save(outreport,info)
    prim=set(reg['primary_columns']); signs={}; tables=[]; selections=[]; pairtables=[]; split_counts={}; seen_questions=set()
    with tempfile.TemporaryDirectory(prefix='phase5_',dir=root) as tmp, threadpool_limits(limits=2):
        work=Path(tmp)
        for split in SPLITS:
            split_start=time.monotonic()
            print('Loading',split,flush=True)
            mm,df,path=read_split(by[split],split,reg,ext,work,pilot)
            g=Groups(df,32 if split=='train' else 64,info['bootstrap'])
            ck(not seen_questions.intersection(g.qids),'Question ID overlaps across splits')
            seen_questions.update(g.qids)
            if not pilot:
                expected_q={'train':5000,'development':300,'transfer':200}[split]
                expected_seeds={0} if split=='train' else {0,1,2}
                ck(g.nq==expected_q and set(g.seeds)==expected_seeds and np.all(np.bincount(g.qi)==len(expected_seeds)),'Question/seed coverage')
            split_counts[split]=dict(rows=len(df),questions=g.nq,pools=len(g.y),families=g.nc)
            records=[]; sels=[]
            for i,name in enumerate(reg['feature_columns']):
                rr,ss,sg=feature_eval(g,mm[i],name,None if split=='development' else signs[name],name in prim,split)
                if split=='development':signs[name]=sg
                records.append(rr);sels.extend(ss)
                if (i+1)%250==0:print(f'{split}: {i+1}/{len(reg["feature_columns"])} signals',flush=True)
            f=pd.DataFrame(records); corrections(f,'within_p',f.primary); tables.append(f)
            sel=pd.DataFrame(sels)
            if len(sel):
                ix=sel.n==N_MAIN
                sub=sel.loc[ix].copy()
                corrections(sub,'delta_p',sub.primary)
                for c in ['delta_p_bh','delta_p_by','delta_p_holm']:sel.loc[ix,c]=sub[c]
            selections.append(sel)
            pairs=pd.DataFrame(paired(g,mm,reg,signs,split))
            if len(pairs):
                for c in ('auc_delta_p','accuracy_delta_p'):corrections(pairs,c)
            pairtables.append(pairs)
            f.to_csv(root/f'{split}_signals.csv',index=False)
            sel.to_parquet(root/f'{split}_selection.parquet',index=False)
            pairs.to_csv(root/f'{split}_paired.csv',index=False)
            histograms(mm,g,reg,root/f'{split}_histograms.parquet',split)
            if split=='development':
                save(root/'frozen_directions.json',dict(mode=mode,source='development',main_budget=N_MAIN,registry_sha256=REG_SHA,phase4_report_sha256=digest(p),signs=signs))
            del mm,g,df;gc.collect();path.unlink()
            split_counts[split]['seconds']=time.monotonic()-split_start
            info.update(counts=split_counts,elapsed_seconds=time.monotonic()-start);save(outreport,info)
            print('Finished',split,split_counts[split],flush=True)
    f=pd.concat(tables,ignore_index=True); sel=pd.concat(selections,ignore_index=True); pairs=pd.concat(pairtables,ignore_index=True)
    f.to_csv(root/'all_signals.csv',index=False); sel.to_parquet(root/'all_selection.parquet',index=False);pairs.to_csv(root/'all_paired.csv',index=False)
    heatmaps(f,root)
    # Discovery shortlist is fixed by development only; transfer is annotated, never used to change its ordering.
    dev=f[f.split=='development'].copy().sort_values(['within_mean','feature'],ascending=[False,True],na_position='last')
    dev['development_rank']=np.arange(1,len(dev)+1)
    tr=f[f.split=='transfer'][['feature','within_mean','within_lo','within_hi','within_p_by']].rename(columns={c:'transfer_'+c for c in ['within_mean','within_lo','within_hi','within_p_by']})
    train=f[f.split=='train'][['feature','within_mean']].rename(columns={'within_mean':'train_within_mean'})
    s=dev.merge(tr,on='feature').merge(train,on='feature')
    s['generalization_gap']=s.train_within_mean-s.transfer_within_mean
    s.to_csv(root/'signal_shortlist.csv',index=False)
    # Distribution figures for all 119 predeclared features on each split.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(root/'primary_distributions.pdf') as pp:
        for split in SPLITS:
            hist=pd.read_parquet(root/f'{split}_histograms.parquet')
            groups={c:h for c,h in hist[hist.feature.isin(prim)].groupby('feature')}
            names=reg['primary_columns']
            for begin in range(0,len(names),12):
                fig,axes=plt.subplots(4,3,figsize=(12,10));fig.suptitle(f'{split}: correct vs incorrect, normalized histograms')
                for ax,c in zip(axes.ravel(),names[begin:begin+12]):
                    h=groups.get(c);ax.set_title(c,fontsize=7)
                    if h is not None:
                        for label,color in [('correct','#31816d'),('incorrect','#c47f34')]:
                            y=h[label].to_numpy(); ax.stairs(y/max(y.sum(),1),np.r_[h.left.to_numpy(),h.right.iloc[-1]],color=color,label=label)
                    ax.tick_params(labelsize=6)
                for ax in axes.ravel()[len(names[begin:begin+12]):]:ax.axis('off')
                from matplotlib.lines import Line2D
                fig.legend(handles=[Line2D([0],[0],color='#31816d',label='Correct'),Line2D([0],[0],color='#c47f34',label='Incorrect')],loc='lower center',ncol=2)
                fig.tight_layout(rect=[0,.035,1,.96]);pp.savefig(fig);plt.close(fig)
    info.update(status='PILOT_REVIEW' if pilot else 'COMPLETE',counts=split_counts,elapsed_seconds=time.monotonic()-start,
        output_sha256={x.name:digest(x) for x in root.iterdir() if x.is_file() and x!=outreport})
    save(outreport,info)
    return info
# Phase 6 uses saved diagnostics. It never runs the language model.
from fractions import Fraction
import re
def parse(s):
    s=s.strip()
    if not re.fullmatch(r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+|\d+/\d+)',s): return None
    try: return str(Fraction(s.replace(',','')))
    except (ValueError,ZeroDivisionError): return None

CAP=1-1e-6
AUDIT=['key','latent_sha','question_id','split','seed','attempt','correct','score','invalid','canonical','confidence','family_id']
TOK=['ref_logp','max_logits','ref_logits','p_norm','alternatives_norm','token_logs','token_scores']
FLAGS=['invalid','missing_marker','repeated_marker','early_eos','truncated','format_mismatch','equivalent_spelling']
def phase1_input(path):
    files=[Path(path)] if path else [x for x in Path('/kaggle/input').rglob('production_report.json') if digest(x)==P1_SHA]
    ck(len(files)==1,f'Expected one matching Phase 1 production_report.json. Set PHASE1_REPORT explicitly. Found {files}')
    p=files[0]; ck(digest(p)==P1_SHA,'Phase 1 report differs from the run used to generate Phase 4')
    r=load(p)
    ck(r['status']=='COMPLETE' and r['counts']==COUNTS,'Phase 1 incomplete')
    return p,{e['path']:e for e in r['shards']}

def verify_scores(a,b,refs):
    ck(a.key.is_unique and b.key.is_unique and len(a)==len(b)>0,'Repeated or missing key')
    for k in AUDIT:
        if k in ('score','confidence'):
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-7,err_msg='Phase 1/4 '+k)
        else:
            ck(a[k].astype('string').fillna('<NULL>').tolist()==b[k].astype('string').fillna('<NULL>').tolist(),'Phase 1/4 mismatch in '+k)
    ck(not a[['key','latent_sha','score','correct',*FLAGS]].isna().any().any(),'Missing diagnostic')
    y=a.correct.to_numpy(bool); s=a.score.to_numpy(float)
    ck(((s>=0)&(s<=1)).all() and np.array_equal(y,s==1) and (s[~y]<=CAP+1e-8).all(),'Full-credit or score bounds')
    L=a.ref_ids.map(len).to_numpy()-a.score_start.to_numpy(int)
    ck((L>=2).all() and (a.score_start==1).all(),'Bad reference span')
    for q,g,ids,raw,gen,ok,can,invalid,trunc,early,missing,repeated in zip(a.question_id,a.gold,a.ref_ids,a.raw,a.generated_ids,y,a.canonical,a.invalid,a.truncated,a.early_eos,a.missing_marker,a.repeated_marker):
        ref=tuple(ids); ck(ref[0]==21017 and ref[-1]==50256 and 50256 not in ref[:-1],'Marker/EOS in reference')
        ck(refs.setdefault(q,(g,ref))==(g,ref),'Reference changed within question')
        text=raw.split('#')[-1].strip()
        v=parse(text); gold=parse(g)
        ck(gold is not None and (v==gold)==ok and (v is None)==invalid and (pd.isna(can) if invalid else v==can),'Numerical label mismatch')
        ck(len(gen)>0 and (gen[-1]!=50256)==trunc and 50256 not in gen[:-1] and ((not trunc) and not text)==early,'Generated EOS flag mismatch')
        ck(('###' not in raw)==missing and (raw.count('###')>1)==repeated,'Answer marker flag mismatch')
    for k in TOK:ck(np.array_equal(a[k].map(len).to_numpy(),L),'Token length mismatch '+k)
    lp,mx,zy,norm,alt,logs,token=[np.concatenate(a[k].to_list()).astype(float) for k in TOK]
    ck(np.isfinite([lp,mx,zy,norm,alt,logs,token]).all(),'Nonfinite token diagnostics')
    ck(((zy<=mx)&(lp<=2e-5)&(alt>=0)&(alt<=norm+2e-5)&(norm<=1.00002)&(norm>0)&(logs<=0)&(token>=0)&(token<=1)).all(),'Token bounds')
    strict=zy<mx
    # A subnormal norm can have large relative error. Keep the stored logs in these cases.
    stable=alt>=np.finfo(np.float32).tiny
    use=strict&stable
    rec=np.minimum(0.,zy[use]-mx[use]+lp[use]-np.log(alt[use]))
    de=np.abs(rec-logs[use]); te=np.abs(np.exp(logs)-token)
    # For equal maxima the reference could be the winner or tied with it.
    equal=(~strict)&stable
    tie_log=np.minimum(0.,lp[equal]-np.log(alt[equal]))
    tie_err=np.minimum(np.abs(logs[equal]),np.abs(tie_log-logs[equal]))
    starts=np.cumsum(L)-L
    reconstructed=np.where(y,1.,np.minimum(CAP,np.exp(np.add.reduceat(logs,starts)/L)))
    err=np.abs(reconstructed-s)
    diag=dict(rows=len(a),tokens=len(logs),correct=int(y.sum()),wrong=int((~y).sum()),
        strict_reconstructed=int(use.sum()),equal_max_winner_id_unavailable=int((~strict).sum()),
        equal_max_negative_log=int(((~strict)&(logs<0)).sum()),subnormal_or_zero_alt=int((~stable).sum()),
        max_log_error=float(de.max(initial=0)),max_token_error=float(te.max(initial=0)),max_score_error=float(err.max(initial=0)),
        token_failures=int((te>2e-6).sum()),log_failures=int((de>2e-4).sum()+(tie_err>2e-4).sum()),
        score_failures=int((err>2e-6).sum()),**{k:int(a[k].sum()) for k in FLAGS})
    ck(not any(v for k,v in diag.items() if k.endswith('_failures')),f'Phase 6 reconstruction failed {diag}')
    small=a[list(dict.fromkeys(['key','question_id','family_id','split','seed','attempt','latent_sha','correct','score',*FLAGS]))].copy()
    small['L']=L;small['reconstructed_score']=reconstructed
    return small,diag

def pool_summary(a,n,b):
    ids=a.iloc[::n][['split','question_id','family_id','seed']].reset_index(drop=True).copy()
    ids['budget']=b
    s=a.score.to_numpy(float).reshape(-1,n)[:,:b]
    y=a.correct.to_numpy(bool).reshape(-1,n)[:,:b]
    ids['accuracy']=y.mean(1);ids['wrong_n']=(~y).sum(1)
    ids['kind']=np.where(y.all(1),'all_correct',np.where(y.any(1),'mixed','all_wrong'))
    for name,keep in [('all',np.ones_like(y)),('wrong',~y)]:
        # Sum multiplicities exactly. Missing wrong-only variance for fewer than two observations.
        records=[]
        for x,k in zip(s,keep):
            v=x[k]; m=len(v)
            if m<2:records.append((v[0] if m else np.nan,np.nan,np.nan,m,np.nan));continue
            _,c=np.unique(v,return_counts=True)
            records.append((v.mean(),v.var() if len(c)>1 else 0.,np.ptp(v),len(c),np.sum(c*(c-1))/(m*(m-1))))
        ids[[name+'_'+k for k in ('mean','variance','range','unique','tie_rate')]]=records
    p=ids.accuracy
    predicted=(1-p)*ids.wrong_variance.fillna(0)+p*(1-p)*(1-ids.wrong_mean.fillna(1))**2
    np.testing.assert_allclose(ids.all_variance,predicted,atol=1e-12)
    return ids

def distribution(t):
    w=t.loc[~t.correct]
    v=w.score.to_numpy(float)
    counts=np.histogram(v,bins=[0,.2,.4,.6,.8,1])[0]
    q=w.groupby('question_id').score.mean()
    out=dict(attempts=len(t),questions=t.question_id.nunique(),accuracy=t.correct.mean(),
         mismatch_rate=t.format_mismatch.mean(),wrong=len(v),questions_with_wrong=len(q),
         wrong_mean_equal_question=q.mean(),wrong_mean=w.score.mean(),wrong_median=w.score.median(),
         wrong_sd=w.score.std(ddof=0),wrong_variance=w.score.var(ddof=0),distinct=w.score.nunique(),
         below_1e_6=(w.score<1e-6).mean(),at_cap=(w.score>=CAP-2e-8).mean(),
         **{f'bin_{i}':int(c) for i,c in enumerate(counts)})
    for z in (.05,.25,.75,.95):out[f'p{int(z*100)}']=w.score.quantile(z) if len(v) else np.nan
    return out

def summarize(a,root):
    dist=[];length=[]; groups=[];variances=[]
    for split,t in a.groupby('split',sort=False):
        n=32 if split=='train' else 64
        ck((t.attempt.to_numpy().reshape(-1,n)==np.arange(n)).all(),'Pool order')
        for k in ['question_id','seed']:
            v=t[k].to_numpy().reshape(-1,n);ck((v==v[:,:1]).all(),'Pool boundary')
        for b in sorted({32,n}):
            sub=t.loc[t.attempt<b]
            pools=pool_summary(t,n,b);groups.append(pools)
            for seed,st in [('all',sub),*sub.groupby('seed')]:
                tags=dict(split=split,seed=seed,budget=b)
                dist.append({**tags,**distribution(st)})
                for kind,bins in [('exact',st.L),('bucket',st.L.clip(upper=5))]:
                    for L,block in st.groupby(bins):
                        length.append(dict(**tags,grouping=kind,length='5+' if kind=='bucket' and L==5 else str(L),**distribution(block)))
                pp=pools if seed=='all' else pools[pools.seed==seed]
                for label,part in [('overall',pp),*pp.groupby('kind')]:
                    r=dict(**tags,kind=label,pools=len(part),questions=part.question_id.nunique())
                    for group in ['wrong','all']:
                        var=part[group+'_variance']; ok=var.notna()
                        r[group+'_eligible']=int(ok.sum())
                        r[group+'_nonzero_fraction']=(var[ok]>0).mean()
                        r[group+'_variance_mean']=var.mean()
                        r[group+'_variance_median']=var.median() if ok.any() else np.nan
                        r[group+'_mean_tie_rate']=part[group+'_tie_rate'].mean()
                        r[group+'_variance_equal_question']=part.groupby('question_id')[group+'_variance'].mean().mean()
                    variances.append(r)
    pd.concat(groups,ignore_index=True).to_parquet(root/'pool_statistics.parquet',index=False)
    pd.DataFrame(variances).to_csv(root/'within_question.csv',index=False)
    pd.DataFrame(dist).to_csv(root/'score_distribution.csv',index=False)
    pd.DataFrame(length).to_csv(root/'answer_lengths.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(12,9),squeeze=False)
    for ax,(split,t) in zip(axes,a[a.attempt<32].groupby('split',sort=False)):
        w=t.loc[~t.correct]
        ax[0].hist(w.score,bins=np.linspace(0,1,21),color='#226858')
        ax[0].set_ylabel(split+'   |   attempts');ax[0].set_xlabel('Score among wrong attempts')
        h=pd.concat(groups); h=h[(h.split==split)&(h.budget==32)]
        ax[1].hist(h.wrong_variance.dropna(),bins=np.linspace(0,.25,21),color='#426e9d')
        ax[1].set_xlabel('Wrong-only variance per eligible pool')
        q=w.groupby(w.L.clip(upper=5)).score.mean()
        ax[2].bar(q.index,q.values,color='#ba7532');ax[2].set_ylim(0,1)
        ax[2].set_xticks([2,3,4,5],['2','3','4','5+']);ax[2].set_xlabel('Mean wrong score by reference length')
    fig.suptitle('Phase 6   /   First 32 attempts per seed   /   Counts and means')
    fig.tight_layout();fig.savefig(root/'score_diagnostics.pdf');plt.close(fig)

def audit(by,p1,entries,root,pilot,p4):
    root.mkdir(parents=True,exist_ok=True)
    rows=[];checks=[];refs={}
    for split in SPLITS:
        for e,d,m in by[split]:
            path=e['path']
            if pilot and not path.endswith('shard_000'):continue
            src=p1.parent/path; mf=src/'manifest.json'; x=entries[path]
            ck(x['rows']==e['rows'] and digest(mf)==x['manifest_sha']==m['source_manifest_sha256'],f'Phase 1 manifest mismatch {path}')
            z=load(mf); f='metadata.parquet'
            ck(z['complete'] and digest(src/f)==z['hash'][f] and digest(d/f)==m['sha256'][f],f'Metadata hash mismatch {path}')
            a=pq.ParquetFile(src/f).read().to_pandas()
            b=pq.ParquetFile(d/f).read(columns=AUDIT).to_pandas()
            ck(len(a)==len(b)==x['rows'] and (a.split==split).all(),'Phase 1/4 shard mismatch')
            if pilot:a=a.iloc[:256];b=b.iloc[:256]
            small,diag=verify_scores(a,b,refs)
            checks.append(dict(path=path,**diag));rows.append(small)
        print('Score checks passed:',split,flush=True)
    allrows=pd.concat(rows,ignore_index=True); ck(allrows.key.is_unique,'Repeated trajectory')
    if not pilot:ck(len(allrows)==256000 and len(refs)==5500,'Audit coverage')
    allrows.to_parquet(root/'verified_scores.parquet',index=False,compression='zstd')
    df=pd.DataFrame(checks);df.to_csv(root/'shard_audit.csv',index=False)
    summarize(allrows,root)
    info=dict(status='PILOT_REVIEW' if pilot else 'COMPLETE',phase1_report_sha256=digest(p1),phase4_report_sha256=digest(p4),
        questions=len(refs),test_opened=False,counts=allrows.split.value_counts().to_dict(),epsilon=1e-6,
        totals={c:float(df[c].max()) if c.startswith('max_') else int(df[c].sum()) for c in df if c!='path'},
        limits='Saved equal maxima do not identify the winner ID. Stored logs used in aggregation. Underflow counted separately.',
        output_sha256={x.name:digest(x) for x in root.iterdir() if x.is_file() and x.name!='phase_06_report.json'})
    save(root/'phase_06_report.json',info)
    print('Phase 6 verified',len(allrows),'scores; maximum error',info['totals']['max_score_error'],flush=True)
    return info

def heatmaps(f,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(root/'metric_heatmaps.pdf') as pdf:
        for split,t in f.groupby('split',sort=False):
            dims=t.feature.str.split('__',n=1,expand=True)
            t=t.assign(setting=dims[0],metric=dims[1])
            table=t.pivot(index='setting',columns='metric',values='within_mean')
            table=table.reindex(index=t.setting.unique(),columns=t.metric.unique())
            table.to_csv(root/(split+'_heatmap.csv'))
            for i in range(0,len(table),36):
                part=table.iloc[i:i+36]
                fig,ax=plt.subplots(figsize=(13,11))
                pal=plt.get_cmap('RdBu').copy();pal.set_bad('#d1d5db')
                im=ax.imshow(part.values,aspect='auto',cmap=pal,vmin=.35,vmax=.65,interpolation='nearest')
                ax.set_xticks(range(len(part.columns)),part.columns,rotation=45,ha='right',fontsize=8)
                ax.set_yticks(range(len(part)),part.index,fontsize=8)
                ax.set_title(f'{split}   /   Within-question AUROC, N = 32   /   Development direction')
                fig.colorbar(im,ax=ax,extend='both',label='Gray cells indicate missing or inapplicable settings')
                fig.tight_layout();pdf.savefig(fig);plt.close(fig)

def execute(phase1=None,phase4=None,mode='production',bootstrap=2000,output=None):
    ck(mode in ('production','pilot') and bootstrap>0,'Invalid mode or bootstrap count')
    start=time.monotonic();self_checks()
    validated=inputs(phase4);p4,r,reg,by,ext=validated
    p1,entries=phase1_input(phase1)
    ck({e['path'] for e in r['shards']}==set(entries),'Phase 1/4 paths differ')
    root=Path(output or f'/kaggle/working/phase_05_06_{mode}')
    root.mkdir(parents=True,exist_ok=True)
    review=root.parent/(root.name+'_review.zip')
    ck(not review.exists() and not any(root.iterdir()),'Use a fresh output directory or clean notebook session. Existing output left untouched.')
    summary=dict(status='STARTED',mode=mode,review=str(review),test_opened=False,script_sha=digest(__file__))
    report=root/'run_report.json';save(report,summary)
    try:
        with threadpool_limits(limits=2):
            a=audit(by,p1,entries,root/'phase_06',mode=='pilot',p4)
            summary.update(status='SCORES_VERIFIED',max_score_error=a['totals']['max_score_error']);save(report,summary)
            b=binary(validated,mode,bootstrap,root/'phase_05')
        ck(a['status']==b['status'] and all(a['counts'][s]==b['counts'][s]['rows'] for s in SPLITS),'Inconsistent coverage')
        summary.update(status=b['status'],seconds=time.monotonic()-start,counts=b['counts'],features=b['feature_count'])
        save(report,summary)
        temp=review.with_suffix('.partial')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for x in root.rglob('*'):
                if x.is_file() and (x.suffix in {'.pdf','.json','.csv'} or x.name in ('pool_statistics.parquet','all_selection.parquet')):
                    if x.name not in {f'{s}_{k}.csv' for s in SPLITS for k in ('signals','paired')}:z.write(x,x.relative_to(root))
        with zipfile.ZipFile(temp) as z:ck(z.testzip() is None,'ZIP verification')
        os.replace(temp,review)
        print('Verified review ZIP',review,flush=True)
        return summary
    except Exception as ex:
        summary.update(status='FAILED',error=str(ex));save(report,summary);raise

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Offline ATML Phase 5 and 6 analysis')
    parser.add_argument('--phase1',required=True,help='Path to production_report.json')
    parser.add_argument('--phase4',required=True,help='Path to phase_04_report.json')
    parser.add_argument('--output',required=True,help='New directory')
    parser.add_argument('--mode',default='production',choices=['production','pilot'])
    args=parser.parse_args()
    execute(args.phase1,args.phase4,args.mode,output=args.output)
