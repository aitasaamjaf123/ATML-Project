"""ATML Phase 4 pilot. No model inference; no test-label inspection."""
import hashlib, json, time, math, zipfile, traceback
from pathlib import Path
from collections import Counter
import numpy as np
import torch as T
import pyarrow as pa
import pyarrow.parquet as pq

D=768
K0=63
RANKS=(28,63,64,128,266)
COMMIT="b1833367b093cd07b15ccaef1be8c57f0850518f"
REV="95f2a10c456afd37129fd1e11eea1db4415223ac"
MODEL="UdeSA/coconut-0.2B-gsm8k-aug"
BASIS_SHA="25c881413c701dad0cb60fbe87f902139f8eb6f75b396e1b3e9c7477d458b85d"
COUNTS={"train":160000,"development":57600,"transfer":38400,"test":253248}
METRICS=['total_distance','net_displacement','straightness','velocity_entropy','alignment','compactness','local_smoothness','curvature']
SPECTRAL=['matrix_entropy','effective_rank','anisotropy']
SPECTRA=[f'{a}_{b}' for a in ['state','centered','movement'] for b in SPECTRAL]
ALL=METRICS+SPECTRA
DIAG=[m for m in METRICS if m!='local_smoothness']+[m for m in SPECTRA if not m.startswith('state_')]
KEYS=['key','question_id','family_id','split','seed','attempt','row','latent_sha']
LABELS=['correct','score','canonical','confidence','invalid']
DEV='cuda' if T.cuda.is_available() else 'cpu'
T.backends.cuda.matmul.allow_tf32=False
T.backends.cudnn.allow_tf32=False
T.set_float32_matmul_precision('highest')

def ck(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=str))
def locate(name,override):
    if override:
        p=Path(override); p=p/name if p.is_dir() else p
        ck(p.is_file(),str(p));return p
    hits=sorted(Path('/kaggle/input').rglob(name))
    ck(len(hits)==1,f'Expected exactly one {name}; found {hits}. Set explicit path in configuration cell.')
    return hits[0]

def inputs(p1=None,p2=None):
    a=locate('production_report.json',p1); b=locate('phase_02_report.json',p2)
    r1,r2=load(a),load(b)
    c=r1['config']
    ck(r1['status']=='COMPLETE' and r1['counts']==COUNTS and r1['trajectories']==509248,'Phase 1 incomplete')
    ck(c['commit']==COMMIT and c['revision']==REV and c['model']==MODEL and c['dropout']==0.1 and c['precision']=='FP32' and c['thoughts']==6,'Phase 1 config')
    ck(r1['baseline']['failures']==0 and r1['baseline']['questions']==100,'Phase 1 parity')
    ck(r2['status']=='COMPLETE' and r2['mode']=='production' and r2['calibration']==10000 and r2['audit']==512 and r2['audit_source']=='gradient_audit','Phase 2 incomplete')
    ck(r2['commit']==COMMIT and r2['revision']==REV and r2['model']==MODEL and r2['dropout']==0 and r2['dtype']=='FP32' and r2['primary_k']==K0,'Phase 2 config')
    bases=b.parent/'bases.npz'
    ck(bases.is_file() and digest(bases)==r2['hashes']['bases']==BASIS_SHA,'Phase 2 basis checksum')
    with np.load(bases,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    names=['shared','activation_pca','centred','normalized','clipped','equal_position','exclude_first']+[f'thought{i}' for i in range(1,7)]+[f'random{i}' for i in range(3)]
    for name in names:
        v=arrays[name+'_V'];ck(v.shape==(D,D) and v.dtype==np.float32 and np.isfinite(v).all(),'basis '+name)
        ck(np.max(abs(v.T@v-np.eye(D)))<0.001,'nonorthogonal '+name)
        if not name.startswith('random'):
            for suffix in ('weights','coord'):
                w=arrays[name+'_'+suffix]
                ck(w.shape==(D,) and np.isfinite(w).all() and w.min()>=0 and abs(w.sum()-1)<1e-4,'weights '+name+suffix)
    ck([r2['fits']['shared']['ranks'][str(i)] for i in (90,95,99)]==[28,63,266],'rank mismatch')
    entries=r1['shards'];ck(len(entries)==107 and len({e['path'] for e in entries})==107,'shard count')
    totals=Counter(); dirs=[]
    for e in entries:
        d=a.parent/e['path']; man=d/'manifest.json'; ck(man.is_file() and digest(man)==e['manifest_sha'],'manifest '+str(d))
        m=load(man); z=m['config']; n=z['n']
        ck(m['complete'] and z['run']==c and z['width']==D and n==(32 if z['split']=='train' else 64),'shard config '+str(d))
        ck(e['path']==f"{z['split']}/seed_{z['pool']}/shard_{z['index']:03d}",'shard path')
        ck(e['rows']==len(z['ids'])*n and len(set(z['ids']))==len(z['ids']),'shard row count')
        for f in ('latents.npy','metadata.parquet'):ck((d/f).is_file(),'missing '+str(d/f))
        shape=np.load(d/'latents.npy',mmap_mode='r',allow_pickle=False)
        ck(shape.shape==(e['rows'],6,D) and shape.dtype==np.float32 and pq.ParquetFile(d/'metadata.parquet').metadata.num_rows==e['rows'],'shard shape')
        totals[z['split']]+=e['rows'];dirs.append((e,d,m))
    ck(dict(totals)==COUNTS,'totals')
    return r1,r2,arrays,dirs,{'phase1_report':str(a),'phase2_report':str(b),'phase1_report_sha256':digest(a),'phase2_report_sha256':digest(b),'bases_sha256':digest(bases)}

def read_pilot(dirs):
    """8 train questions, 4 development questions per seed; preserve entire candidate groups."""
    hs=[];meta=[];used=[]
    for e,d,m in dirs:
        c=m['config']
        if c['index']!=0 or c['split'] not in ('train','development'):continue
        for f in ('latents.npy','metadata.parquet'):ck(digest(d/f)==m['hash'][f],'shard hash '+str(d/f))
        H=np.load(d/'latents.npy',mmap_mode='r')
        count=(8 if c['split']=='train' else 4)*c['n']
        rows=pq.read_table(d/'metadata.parquet',columns=KEYS+LABELS).slice(0,count).to_pylist()
        X=np.array(H[:count],copy=True)
        for i,r in enumerate(rows):
            expected=f"{c['split']}/{c['pool']}/{c['ids'][i//c['n']]}/{i%c['n']}"
            ck(r['key']==expected and r['row']==i and r['split']==c['split'] and r['seed']==c['pool'] and r['question_id']==c['ids'][i//c['n']] and r['attempt']==i%c['n'],'row alignment')
            ck(hashlib.sha256(X[i].tobytes()).hexdigest()==r['latent_sha'],'latent row hash')
            ck(0<=r['score']<=1 and (r['score']==1)==r['correct'],'score range')
        hs.append(X);meta+=rows;used.append(e['path'])
    H=np.concatenate(hs);ck(H.shape==(1024,6,D) and len(set(r['key'] for r in meta))==1024 and np.isfinite(H).all(),'pilot coverage')
    return H,meta,used

def weight(w):
    a=np.asarray(w,dtype=np.float64);ck(np.isfinite(a).all() and a.min()>=0 and a.sum()>0,'invalid weights')
    return (a/a.mean()).astype(np.float32)
def rank95(r,name):return int(r['fits'][name]['ranks']['95'])
def registry(arr,r):
    """Predeclared; no answer data used. Returns state maps and position-matched maps."""
    reg=[];names=set()
    def add(name,basis,rank,weighted=False,source=None,shuffle=None,tag='control',offset=False):
        ck(name not in names,name);names.add(name)
        reg.append(dict(name=name,kind='fixed',basis=basis,rank=rank,weighted=weighted,weight_source=source,shuffle=shuffle,group=tag,subtract_pca_mean=offset,metrics=ALL))
    add('S0','identity',D,tag='primary')
    add('S1','shared',K0,tag='primary')
    add('S2','shared',K0,True,'shared',tag='primary')
    add('S3','shared',D,True,'shared',tag='primary')
    add('S4','coord',K0,tag='primary')
    add('S5','coord',K0,True,'coord',tag='primary')
    add('S6','coord',D,True,'coord',tag='primary')
    for k in RANKS:
        if k!=K0:
            for b in ('shared','coord'):
                for w in (False,True):add(f'{b}_k{k}_'+('weighted' if w else 'flat'),b,k,w,b if w else None,tag='rank')
        add(f'pca_k{k}','activation_pca',k)
        add(f'pca_fitmean_k{k}','activation_pca',k,offset=True)
        add(f'complement_k{k}','complement',k)
        # The matched complement subset uses the next k gradient directions.
        add(f'complement_rankmatched_k{k}','complement_equal',k)
        for i in range(3):add(f'random{i}_k{k}',f'random{i}',k)
        for b in ('centred','normalized','clipped','equal_position','exclude_first'):
            for w in (False,True):add(f'{b}_k{k}_'+('weighted' if w else 'flat'),b,k,w,b if w else None,tag='calibration')
    for b in ('centred','normalized','clipped','equal_position','exclude_first'):
        k=rank95(r,b)
        if k not in RANKS:
            for w in (False,True):add(f'{b}_own95_'+('weighted' if w else 'flat'),b,k,w,b if w else None,tag='calibration')
        add(f'{b}_all_weighted',b,D,True,b,tag='calibration')
    for b in ('shared','coord'):
        for k in (K0,D):
            for i in range(3):
                add(f'{b}_k{k}_shuffle{i}',b,k,True,b,shuffle=i,tag='weight_control')
                add(f'{b}_k{k}_random{i}_weights',f'random{i}',k,True,b,tag='weight_control')
            add(f'{b}_k{k}_pca_weights','activation_pca',k,True,b,tag='weight_control')
    for t in range(1,7):
        b=f'thought{t}'
        for typ,k in [('fixed',K0),('own95',rank95(r,b))]:
            for w in (False,True):
                add(f'lens{t}_{typ}_'+('weighted' if w else 'flat'),b,k,w,b if w else None,tag='lens')
    for mode,ks in [('fixed',[K0]*6),('own95',[rank95(r,f'thought{t}') for t in range(1,7)])]:
        for w in (False,True):
            for basis in ('svd','coord'):
                name=f'position_{basis}_{mode}_'+('weighted' if w else 'flat')
                ck(name not in names,name);names.add(name)
                reg.append(dict(name=name,kind='position',basis=basis,ranks=ks,weighted=w,group='position',metrics=ALL,diagnostic_metrics=DIAG))
    return reg

def entropy(p):
    return -(p*np.log(np.where(p>0,p,1))).sum(axis=-1)
def spectrum(X):
    # FP32 states/projections; float64 accumulation for small Gram matrices only.
    # This avoids treating float32 Gram roundoff as small genuine singular values.
    Y=X.to(T.float64)
    G=(Y@Y.transpose(-1,-2)).cpu().numpy()
    E=np.linalg.eigvalsh((G+G.swapaxes(-1,-2))*0.5)
    scale=np.maximum(abs(E).max(1),np.finfo(np.float64).tiny)
    ck(np.all(E.min(1)>=-1e-10*scale),'non-PSD Gram')
    E=np.where(E>1e-12*scale[:,None],E,0)
    total=E.sum(1);sig=np.sqrt(E)
    p=np.divide(E,total[:,None],out=np.zeros_like(E),where=total[:,None]>0)
    s=sig.sum(1);q=np.divide(sig,s[:,None],out=np.zeros_like(sig),where=s[:,None]>0)
    out=np.stack([entropy(p),np.exp(entropy(q)),p.max(1)],1)
    out[total==0]=np.nan
    return out.astype(np.float32)
def cos(a,b):
    an=a.norm(dim=-1);bn=b.norm(dim=-1);ok=(an>0)&(bn>0)
    return T.where(ok,((a*b).sum(-1)/T.where(ok,an*bn,T.ones_like(an))).clamp(-1,1),T.nan)
def metrics(X, diagnostic=False, increments=None):
    M=X[:,1:]-X[:,:-1] if increments is None else increments
    L=M.norm(dim=-1);total=L.sum(1);d=X[:,-1]-X[:,0] if increments is None else M.sum(1);disp=d.norm(dim=-1)
    safe=T.where(total>0,total,T.ones_like(total));p=L/safe[:,None]
    ent=-(p*T.log(T.where(p>0,p,T.ones_like(p)))).sum(1)
    C=X-X.mean(1,keepdim=True)
    vals=[total,disp,T.where(total>0,disp/safe,T.nan),T.where(total>0,ent,T.nan),
          cos(M,d[:,None]).mean(1),C.square().sum(-1).mean(1).sqrt(),cos(X[:,:-1],X[:,1:]).mean(1),
          T.acos(cos(M[:,:-1],M[:,1:])).sum(1)]
    out={n:v.cpu().numpy() for n,v in zip(METRICS,vals) if not diagnostic or n!='local_smoothness'}
    for prefix,Y in [('state',X),('centered',C),('movement',M)]:
        if diagnostic and prefix=='state':continue
        a=spectrum(Y)
        out.update({f'{prefix}_{n}':a[:,i] for i,n in enumerate(SPECTRAL)})
    return out
def cumulative(M):
    return T.cat([T.zeros_like(M[:,:1]),M.cumsum(1)],1)

class Engine:
    def __init__(self,arrays,reg,device=DEV):
        self.a=arrays;self.reg=reg;self.device=device;self.v={};self.idx={}
        for k in arrays:
            if k.endswith('_V'):self.v[k[:-2]]=T.as_tensor(arrays[k].copy(),device=device)
    def vec(self,a):return T.as_tensor(np.asarray(a,dtype=np.float32),device=self.device)
    def coords(self,key):
        if key not in self.idx:self.idx[key]=np.argsort(-self.a[key+'_coord'],kind='stable')
        return self.idx[key]
    def importance(self,source,k):
        if source=='coord':return self.a['shared_coord'][self.coords('shared')[:k]]
        return self.a[source+'_weights'][:k]
    def fixed(self,H,s,cache):
        b,k=s['basis'],s['rank']
        if b=='identity':return H
        if b=='coord':X=H[:,:,self.coords('shared')[:k]]
        else:
            key='shared' if b.startswith('complement') else b
            if key not in cache:cache[key]=H@self.v[key]
            X=cache[key]
            if b=='complement':X=X[:,:,k:]
            elif b=='complement_equal':X=X[:,:,k:2*k]
            else:X=X[:,:,:k]
            if s['subtract_pca_mean']:X=X-(self.vec(self.a['activation_pca_mean'])@self.v[b][:,:k])
        if s['weighted']:
            w=weight(self.importance(s['weight_source'],k))
            if s['shuffle'] is not None:w=np.random.default_rng(4310+s['shuffle']).permutation(w)
            X=X*self.vec(np.sqrt(w))
        return X
    def posmap(self,h,t,s):
        b=f'thought{t+1}';k=s['ranks'][t]
        if s['basis']=='coord':
            ix=self.coords(b)[:k];z=h[:,ix]
            if s['weighted']:z=z*self.vec(np.sqrt(weight(self.a[b+'_coord'][ix])))
            out=T.zeros_like(h);out[:,ix]=z;return out
        v=self.v[b][:,:k];z=h@v
        if s['weighted']:z=z*self.vec(np.sqrt(weight(self.a[b+'_weights'][:k])))
        return z@v.T
    def position(self,H,s):
        X=T.stack([self.posmap(H[:,t],t,s) for t in range(6)],1)
        M=T.stack([self.posmap(H[:,t+1]-H[:,t],t+1,s) for t in range(5)],1)
        B=T.stack([self.posmap(H[:,t],t+1,s)-X[:,t] for t in range(5)],1)
        err=(X[:,1:]-X[:,:-1]-M-B).norm(dim=-1)
        scale=(X[:,1:].norm(dim=-1)+X[:,:-1].norm(dim=-1)+M.norm(dim=-1)+B.norm(dim=-1)).clamp_min(1e-10)
        ck(float((err/scale).max())<1e-5,'movement/drift identity')
        return X,M,B
    def independent(self,H,r):
        d={}
        for t in range(6):
            b=f'thought{t+1}'
            for tag,k in [('fixed',K0),('own95',rank95(r,b))]:
                for fam in ['svd','coord']:
                    if fam=='svd':z=H[:,t]@self.v[b][:,:k];w=self.a[b+'_weights'][:k]
                    else:
                        ix=self.coords(b)[:k];z=H[:,t,ix];w=self.a[b+'_coord'][ix]
                    n=z.norm(dim=-1);den=H[:,t].square().sum(-1)
                    vals=[n,(z*self.vec(np.sqrt(weight(w)))).norm(dim=-1),T.where(den>0,n.square()/den,T.nan)]
                    for name,value in zip(('magnitude','weighted_magnitude','retained_energy'),vals):
                        d[f'individual_{fam}_t{t+1}_{tag}__{name}']=value.cpu().numpy()
        return d
    @T.inference_mode()
    def features(self,H,r):
        H=T.as_tensor(H,device=self.device,dtype=T.float32)
        cache={};out={}
        for s in self.reg:
            name=s['name']
            if s['kind']=='fixed':x=self.fixed(H,s,cache);a=metrics(x)
            else:
                x,m,b=self.position(H,s);a=metrics(x)
                for tag,step in [('move',m),('drift',b)]:
                    for f,z in metrics(cumulative(step),True,increments=step).items():out[f'{name}_{tag}__{f}']=z
            out.update({f'{name}__{f}':z for f,z in a.items()})
        out.update(self.independent(H,r))
        ck(all(v.shape==(len(H),) and not np.isinf(v).any() for v in out.values()),'feature shape/inf')
        return out

def direct_spec(X):
    s=np.linalg.svd(np.asarray(X,dtype=np.float64),compute_uv=False)
    e=s*s; p=np.divide(e,e.sum(1,keepdims=True),out=np.zeros_like(e),where=e.sum(1,keepdims=True)>0)
    q=np.divide(s,s.sum(1,keepdims=True),out=np.zeros_like(s),where=s.sum(1,keepdims=True)>0)
    out=np.stack([entropy(p),np.exp(entropy(q)),p.max(1)],1);out[e.sum(1)==0]=np.nan
    return out

def checks(engine,H):
    dev=engine.device
    def ten(v):return T.as_tensor(v,dtype=T.float32,device=dev)
    def close(a,b,tol=1e-4):np.testing.assert_allclose(a,b,atol=tol,rtol=tol,equal_nan=True)
    results=[]
    def pass_(s):results.append(s)
    x=ten([[[0.,0.],[1,0],[2,0],[3,0],[4,0],[5,0]]])
    a=metrics(x);close(a['total_distance'],[5]);close(a['straightness'],[1]);close(a['velocity_entropy'],[np.log(5)]);close(a['curvature'],[0]);pass_('collinear movement and equal step entropy')
    close(spectrum(x),[[0,1,1]]);close(spectrum(ten([np.eye(6,dtype=np.float32)])),[[np.log(6),6,1/6]]);pass_('rank one and equal singular values')
    static=metrics(ten(np.ones((1,6,2),np.float32)));close(static['total_distance'],[0]);close(static['straightness'],[np.nan]);close(static['movement_effective_rank'],[np.nan]);pass_('stationary and undefined')
    x=ten(H[:16]);a=metrics(x)
    q=engine.v['random0'];b=metrics(x@q)
    for k in ALL:close(a[k],b[k],tol=.003 if k=='curvature' else .0005)
    pass_('full orthonormal rotation')
    close(weight(np.ones(63)),np.ones(63));pass_('uniform mean-one weights')
    for factor in (.25,4):
        b=metrics(x*factor)
        for k in SPECTRA:close(a[k],b[k],.0001)
    pass_('spectral scale invariance')
    b=metrics(x+ten(np.full((D,),.5)))
    for k in ['total_distance','compactness']+[z for z in SPECTRA if not z.startswith('state_')]:close(a[k],b[k],.0002)
    pass_('translation invariance for changes and centered states')
    # Actual representative matrices and direct-SVD oracle.
    errors=[]
    for name in ['S0','S1','S2','S3','S5']:
        s=next(a for a in engine.reg if a['name']==name);y=engine.fixed(x,s,{})
        for Y in [y,y-y.mean(1,keepdim=True),y[:,1:]-y[:,:-1]]:
            a=spectrum(Y);b=direct_spec(Y.cpu().numpy())
            close(a,b,2e-4);errors.append(float(np.nanmax(np.abs(a-b))))
    pass_('Gram vs direct SVD on real trajectories')
    y=ten(H[:2]);same=y[:,:1].expand(-1,6,-1);s=next(a for a in engine.reg if a['kind']=='position')
    X,M,B=engine.position(same,s);close(M.cpu().numpy(),np.zeros((2,5,D)),1e-6)
    close((X[:,1:]-X[:,:-1]).cpu().numpy(),B.cpu().numpy(),1e-5)
    pass_('fixed state with changing projection: movement zero')
    # One fixed map commutes with differencing; no changing-map drift.
    s=next(a for a in engine.reg if a['name']=='S2');z=engine.fixed(y,s,{})
    v=engine.v['shared'][:,:K0];w=engine.vec(np.sqrt(weight(engine.a['shared_weights'][:K0])))
    close((z[:,1:]-z[:,:-1]).cpu().numpy(),(((y[:,1:]-y[:,:-1])@v)*w).cpu().numpy(),1e-4)
    pass_('shared weighted difference identity')
    return results,max(errors)

def run(p1=None,p2=None,batch_size=128):
    root=Path('/kaggle/working/phase_04_pilot') if Path('/kaggle/working').exists() else Path('phase_04_pilot')
    root.mkdir(exist_ok=True,parents=True)
    report={'status':'STARTED','device':DEV,'torch':str(T.__version__),'numpy':np.__version__,'precision':'FP32 states/projection/geometric features; FP64 small spectral Gram accumulation and eigensolver','batch_size':batch_size}
    t=time.monotonic()
    try:
        r1,r2,arrays,dirs,prov=inputs(p1,p2);report.update(provenance=prov,all_shard_manifests=107)
        H,meta,used=read_pilot(dirs);report.update(pilot_rows=len(H),pilot_shards=used,question_seed_groups=len(set((r['question_id'],r['seed']) for r in meta)))
        reg=registry(arrays,r2);engine=Engine(arrays,reg)
        results,e=checks(engine,H);report.update(checks=results,max_direct_svd_error=e)
        print('Mathematical checks passed:',results,flush=True)
        parts={};timings=[];start=time.monotonic()
        for i in range(0,len(H),batch_size):
            tb=time.monotonic();a=engine.features(H[i:i+batch_size],r2)
            if parts:ck(list(parts)==list(a),'registry changed')
            for k,v in a.items():parts.setdefault(k,[]).append(v)
            if DEV=='cuda':T.cuda.synchronize()
            timings.append(time.monotonic()-tb)
            print(f'{min(i+batch_size,len(H))}/{len(H)} processed, {timings[-1]:.1f}s',flush=True)
        elapsed=time.monotonic()-start;f={k:np.concatenate(v).astype(np.float32) for k,v in parts.items()}
        primary=[k for k in f if k.split('__')[0] in [f'S{i}' for i in range(7)]]
        ck(len(primary)==119 and all(np.isfinite(f[k]).any() for k in primary),'primary coverage')
        # Features contain only key and computed numbers. Labels are kept separately.
        pq.write_table(pa.table({'key':[r['key'] for r in meta],**f}),root/'pilot_features.parquet',compression='zstd')
        pq.write_table(pa.Table.from_pylist(meta),root/'pilot_metadata.parquet',compression='zstd')
        registry_out={'representations':reg,'feature_columns':list(f),'primary_columns':primary,'ranks':list(RANKS),'individual_columns':[k for k in f if k.startswith('individual_')],'diagnostic_convention':'origin-zero cumulative paths; omit local smoothness and uncentered state spectra; centered and movement diagnostics retained','undefined':'NaN, no imputation; zero vectors or all-zero spectrum flagged'}
        save(root/'feature_registry.json',registry_out)
        missing={k:int(np.isnan(v).sum()) for k,v in f.items()}
        save(root/'missing_values.json',missing)
        report.update(status='PILOT_REVIEW',representations=len(reg),primary_features=len(primary),total_features=len(f),
          undefined_counts_summary={'columns_with_missing':sum(v>0 for v in missing.values()),'all_missing_columns':sum(v==len(H) for v in missing.values()),'primary_missing':{k:missing[k] for k in primary if missing[k]}},
          feature_seconds=elapsed,rows_per_second=len(H)/elapsed,naive_full_feature_hours=509248*elapsed/len(H)/3600,
          group_counts=dict(Counter(s['group'] for s in reg)),peak_gpu_GB=T.cuda.max_memory_allocated()/1e9 if DEV=='cuda' else None)
        ck(pq.ParquetFile(root/'pilot_features.parquet').metadata.num_rows==len(H),'readback')
        report['output_sha256']={f.name:digest(f) for f in root.iterdir() if f.is_file() and f.name!='pilot_report.json'}
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        report['seconds']=time.monotonic()-t;save(root/'pilot_report.json',report)
        zip_path=root.parent/'phase_04_pilot_review.zip'
        with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
            for k in ['pilot_report.json','feature_registry.json','missing_values.json']:
                if (root/k).exists():z.write(root/k,k)
        print(json.dumps(report,indent=2,default=str));print('Review ZIP:',zip_path)
    return report
