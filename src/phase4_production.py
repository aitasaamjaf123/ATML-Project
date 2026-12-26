"""ATML Phase 4 full feature production. Uses the exact reviewed phase4.py engine."""
from pathlib import Path
import hashlib, json, time, zipfile, shutil, traceback, os
from collections import Counter
import numpy as np
import torch as T
import pyarrow as pa
import pyarrow.parquet as pq
import phase4 as P

PILOT_PHASE1_SHA='aad857a08fe615aa1bb4a53e3f09444c4c632358a07c86ab9a018f38a77a66ec'
PILOT_PHASE2_SHA='18966e44949da602f0b136fe5b7054f683928f259b68d813c7417bb90e95748f'
PILOT_REGISTRY_SHA='990f566fd98bc8cc93dff69f209348b0820e4c9bc73172dfd56041d414381e9c'
N_FEATURES=3357
FILES=('primary_features.parquet','extended_features.parquet','metadata.parquet')
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    P.save(tmp,obj);os.replace(tmp,path)

def counts_schema(reg,cols):
    primary=[k for k in cols if k.split('__')[0] in [f'S{i}' for i in range(7)]]
    P.ck(len(reg)==181 and len(cols)==N_FEATURES and len(set(cols))==len(cols) and len(primary)==119,'registry coverage')
    return {'representations':reg,'feature_columns':cols,'primary_columns':primary,'ranks':list(P.RANKS),
      'individual_columns':[k for k in cols if k.startswith('individual_')],
      'diagnostic_convention':'origin-zero cumulative paths; omit local smoothness and uncentered state spectra; centered and movement diagnostics retained',
      'undefined':'NaN, no imputation; zero vectors or all-zero spectrum flagged'}

def audit_input(e,d,m):
    for f in ('latents.npy','metadata.parquet'):
        P.ck(P.digest(d/f)==m['hash'][f],f'Input hash: {d/f}')
    H=np.load(d/'latents.npy',mmap_mode='r',allow_pickle=False)
    rows=pq.read_table(d/'metadata.parquet',columns=P.KEYS+P.LABELS).to_pylist()
    c=m['config']; n=c['n']
    P.ck(len(H)==len(rows)==e['rows'],'row count')
    for i,r in enumerate(rows):
        exp=f"{c['split']}/{c['pool']}/{c['ids'][i//n]}/{i%n}"
        P.ck((r['key'],r['row'],r['split'],r['seed'],r['question_id'],r['attempt'])==
            (exp,i,c['split'],c['pool'],c['ids'][i//n],i%n),'metadata key mismatch')
        P.ck(hashlib.sha256(H[i].tobytes()).hexdigest()==r['latent_sha'],'latent row hash mismatch')
        P.ck(0<=r['score']<=1 and (r['score']==1)==r['correct'],'label range')
    return H,rows

def read_key(path):
    return pq.read_table(path,columns=['key'])['key'].to_pylist()

def verify_output(d,cfg,source_manifest,cols,keys):
    mf=d/'manifest.json'
    if not mf.is_file():return None
    try:
        m=P.load(mf)
        if not (m['complete'] and m['config']==cfg and m['source_manifest_sha256']==source_manifest and m['rows']==len(keys)):return None
        if set(m['missing'])!=set(cols) or any(type(x)!=int or not 0<=x<=len(keys) for x in m['missing'].values()):return None
        for f in FILES:
            p=d/f
            if not p.is_file() or P.digest(p)!=m['sha256'][f] or read_key(p)!=keys:return None
        primary=[k for k in cols if k.split('__')[0] in [f'S{i}' for i in range(7)]]
        extended=[k for k in cols if k not in set(primary)]
        if pq.ParquetFile(d/FILES[0]).schema_arrow.names!=['key']+primary:return None
        if pq.ParquetFile(d/FILES[1]).schema_arrow.names!=['key']+extended:return None
        return m
    except (OSError,ValueError,KeyError,TypeError,pa.ArrowException):
        return None

def write_shard(engine,r2,H,rows,d,cfg,source_manifest,registry,batch_size):
    d.mkdir(parents=True,exist_ok=True)
    (d/'manifest.json').unlink(missing_ok=True)
    keys=[r['key'] for r in rows];cols=registry['feature_columns'];prim=registry['primary_columns']
    ext=[k for k in cols if k not in set(prim)]
    values=np.empty((len(H),len(cols)),dtype=np.float32)
    start=time.monotonic()
    for i in range(0,len(H),batch_size):
        x=np.array(H[i:i+batch_size],copy=True)
        P.ck(np.isfinite(x).all(),'nonfinite latent')
        f=engine.features(x,r2)
        P.ck(list(f)==cols,'feature order mismatch')
        values[i:i+len(x)]=np.column_stack(list(f.values()))
    if P.DEV=='cuda':T.cuda.synchronize()
    feature_secs=time.monotonic()-start
    P.ck(not np.isinf(values).any(),'infinite feature')
    ix={k:i for i,k in enumerate(cols)}
    missing=dict(zip(cols,np.isnan(values).sum(0).astype(int).tolist()))
    for names,name in [(prim,FILES[0]),(ext,FILES[1])]:
        # One row group per shard; compression and selective column reads support later statistics.
        tb=pa.table({'key':keys,**{k:pa.array(np.ascontiguousarray(values[:,ix[k]]),type=pa.float32()) for k in names}})
        tmp=d/(name+'.tmp')
        pq.write_table(tb,tmp,compression='zstd',compression_level=1,use_dictionary=['key'],write_statistics=False,row_group_size=len(H))
        os.replace(tmp,d/name);del tb
    tmp=d/(FILES[2]+'.tmp')
    pq.write_table(pa.Table.from_pylist(rows),tmp,compression='zstd',compression_level=1)
    os.replace(tmp,d/FILES[2])
    hashes={f:P.digest(d/f) for f in FILES}
    manifest=dict(complete=True,config=cfg,source_manifest_sha256=source_manifest,rows=len(keys),sha256=hashes,
                  missing=missing,feature_seconds=feature_secs,bytes=sum((d/f).stat().st_size for f in FILES))
    atomic_json(d/'manifest.json',manifest)
    P.ck(verify_output(d,cfg,source_manifest,cols,keys) is not None,'Output validation failed')
    return manifest

def production(p1=None,p2=None,batch_size=128,previous=None,root=None):
    P.ck(P.DEV=='cuda','Production requires GPU. Pilot can run on CPU.')
    root=Path(root or '/kaggle/working/phase_04_production')
    root.mkdir(parents=True,exist_ok=True)
    rpath=root/'phase_04_report.json'
    t=time.monotonic()
    report=dict(status='STARTED',counts={},shards=[],batch_size=batch_size,precision='FP32 geometry and storage; FP64 small spectral Gram accumulation/eigensolver')
    missing=Counter();counts=Counter()
    try:
        r1,r2,arr,dirs,prov=P.inputs(p1,p2)
        P.ck(prov['phase1_report_sha256']==PILOT_PHASE1_SHA and prov['phase2_report_sha256']==PILOT_PHASE2_SHA,'Inputs differ from reviewed pilot')
        reg=P.registry(arr,r2);engine=P.Engine(arr,reg)
        H,rows,used=P.read_pilot(dirs)
        checks,error=P.checks(engine,H);sample=engine.features(H[:batch_size],r2)
        registry=counts_schema(reg,list(sample));registry_path=root/'feature_registry.json'
        atomic_json(registry_path,registry)
        P.ck(P.digest(registry_path)==PILOT_REGISTRY_SHA,'Registry differs from successful pilot')
        # Identity includes the actual numeric engine, plan, and input bytes. Strict resume preserves comparability.
        config=dict(engine_sha256=P.digest(Path(P.__file__)),production_sha256=P.digest(Path(__file__)),registry_sha256=P.digest(registry_path),
            phase1_report_sha256=PILOT_PHASE1_SHA,phase2_report_sha256=PILOT_PHASE2_SHA,bases_sha256=P.BASIS_SHA,
            batch_size=batch_size,torch=str(T.__version__),numpy=np.__version__,gpu=T.cuda.get_device_name(0),
            precision=report['precision'])
        atomic_json(root/'production_config.json',config)
        report.update(status='GENERATING',provenance=prov,config=config,checks=checks,max_direct_svd_error=error,
                      representations=len(reg),primary_features=119,total_features=N_FEATURES)
        print('Verified inputs, registry and mathematical checks. Starting production.',flush=True)
        atomic_json(rpath,report)
        if previous:
            previous=Path(previous);P.ck(previous.is_dir() and previous.resolve()!=root.resolve(),'Invalid previous output folder')
        cols=registry['feature_columns'];seen=set();written=0;feature_seconds=0.
        for index,(e,d,m) in enumerate(dirs,1):
            H,rows=audit_input(e,d,m);keys=[r['key'] for r in rows]
            P.ck(len(set(keys))==len(keys) and not seen.intersection(keys),'Duplicate trajectory key across shards')
            seen.update(keys)
            out=root/e['path'];mf=e['manifest_sha']
            info=verify_output(out,config,mf,cols,keys);status='skipped'
            if info is None and previous:
                old=previous/e['path']
                oldinfo=verify_output(old,config,mf,cols,keys)
                if oldinfo is not None:
                    out.mkdir(parents=True,exist_ok=True);(out/'manifest.json').unlink(missing_ok=True)
                    for name in FILES:shutil.copyfile(old/name,out/name)
                    shutil.copyfile(old/'manifest.json',out/'manifest.json')
                    info=verify_output(out,config,mf,cols,keys);P.ck(info is not None,'Resume restore failed');status='restored'
            if info is None:
                # Do not start a new shard if disk cannot safely hold output and temporary Parquet file.
                P.ck(shutil.disk_usage(root).free>len(H)*N_FEATURES*4*2+200_000_000,'Insufficient free output disk')
                info=write_shard(engine,r2,H,rows,out,config,mf,registry,batch_size);status='written';written+=len(H);feature_seconds+=info['feature_seconds']
            missing.update(info['missing']);counts[m['config']['split']]+=len(H)
            report['shards'].append(dict(path=e['path'],rows=len(H),status=status,manifest_sha256=P.digest(out/'manifest.json'),bytes=info['bytes'],feature_seconds=info['feature_seconds']))
            report.update(counts=dict(counts),trajectories=len(seen),seconds=time.monotonic()-t,new_rows=written,new_feature_seconds=feature_seconds,peak_gpu_GB=T.cuda.max_memory_allocated()/1e9)
            atomic_json(root/'missing_values.json',{k:missing[k] for k in cols});atomic_json(rpath,report)
            speed=written/max(feature_seconds,1e-12)
            print(f"{index}/107 {e['path']} {status} | {len(seen):,}/509,248 | feature rate {speed:.1f}/s | {report['seconds']/60:.1f} min",flush=True)
        P.ck(dict(counts)==P.COUNTS and len(seen)==509248 and len(report['shards'])==107,'final coverage')
        report.update(status='COMPLETE',missing_summary={'columns_with_missing':sum(v>0 for v in missing.values()),'all_missing_columns':sum(v==len(seen) for v in missing.values()),'primary_missing':{k:missing[k] for k in registry['primary_columns'] if missing[k]>0}},
                      output_bytes=sum(s['bytes'] for s in report['shards']))
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc());raise
    finally:
        report['seconds']=time.monotonic()-t;atomic_json(rpath,report)
        review=root.parent/'phase_04_production_review.zip'
        with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
            for n in ('phase_04_report.json','feature_registry.json','missing_values.json','production_config.json'):
                if (root/n).is_file():z.write(root/n,n)
        print('Status:',report['status'],'Review ZIP:',review,flush=True)
    return report
