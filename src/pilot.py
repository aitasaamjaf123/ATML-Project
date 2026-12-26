"""ATML Phase 1. Training-only FP32 pilot. No production launch."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HF_HUB_DISABLE_XET']='1'
import json, re, hashlib, time, tempfile, zipfile, shutil, sys, traceback, gc
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import torch as T, transformers
from transformers import GPT2LMHeadModel, AutoTokenizer
from huggingface_hub import snapshot_download

ROOT=Path('phase_01_pilot')
ROOT.mkdir(exist_ok=True)
DEV='cuda' if T.cuda.is_available() else 'cpu'
TRAIN='ad2a02fd60e3673cbeb38508e29b264611134569fcc4bca099c4f7cc85ae7de5'
MARK='###'
LIMIT=16
T.backends.cuda.matmul.allow_tf32=False
T.backends.cudnn.allow_tf32=False
T.set_float32_matmul_precision('highest')
T.use_deterministic_algorithms(True)
def sha(b): return hashlib.sha256(b).hexdigest()
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str))
def check(ok,msg):
    if not ok: raise ValueError(msg)
COMMIT='b1833367b093cd07b15ccaef1be8c57f0850518f'
BASE=f'https://raw.githubusercontent.com/aitasaamjaf123/ATML-Project/{COMMIT}/phase_00_reference/'
def fetch(name):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    with requests.Session() as s:
        s.mount('https://',HTTPAdapter(max_retries=Retry(total=1,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
        try:
            r=s.get(BASE+name,timeout=(15,60))
            r.raise_for_status()
            if r.content.startswith(b'{'): return r.content
        except requests.RequestException:
            pass
        import base64
        blobs={'configs/experiment_config.json': '643ec3216c37ab057507f9eb0be1e0e51c3b3821', 'datasets/train.jsonl': '30310a5242a6a750ab76e8828d32c00d2019abb6', 'manifests/dataset_checksums.json': 'da2b0122fd7826c2bc2a0005507b06d2f807630c'}
        print('Using GitHub blob API for',name)
        r=s.get('https://api.github.com/repos/aitasaamjaf123/ATML-Project/git/blobs/'+blobs[name],timeout=(15,60))
        r.raise_for_status()
        return base64.b64decode(r.json()['content'])
def data(read=fetch):
    global MODEL,REV,THOUGHTS,N,DROP,EPS,WIDTH
    manifest=read('manifests/dataset_checksums.json')
    check(sha(manifest)=='4cca4aaabdec8a4b9068cbb6e353a650ad6270878fa2dd003eccfc699b583745','Phase 0 manifest mismatch')
    hashes=json.loads(manifest)
    def verified(name):
        b=read(name)
        check(sha(b)==hashes[name],'Checksum mismatch: '+name)
        return b
    cfg=json.loads(verified('configs/experiment_config.json'))
    train=verified('datasets/train.jsonl')
    check(sha(train)==TRAIN,'unexpected Phase 0 training split')
    MODEL,REV=cfg['model'],cfg['model_revision']
    THOUGHTS,WIDTH=cfg['latent_thoughts'],cfg['hidden_dimension']
    gen=cfg['generation']
    N,DROP=gen['train_attempts'],gen['dropout']
    EPS=cfg['correctness']['epsilon']
    check(gen['train_seeds']==[0] and gen['retain_duplicates'] and gen['decoding']=='greedy' and N==32,'unsupported protocol')
    rows=records(train)
    save(ROOT/'phase_00_config.json',cfg)
    print('Verified GitHub Phase 0:',COMMIT,MODEL,REV,len(rows),'questions',N,'attempts',DROP,'dropout')
    return rows
def records(b):
    a=list(map(json.loads,b.splitlines()))
    check(len(a)==5000 and len({r['question_id'] for r in a})==5000 and all(r['experiment_split']=='train' for r in a),'train split')
    return a[:100]
def load_model(local=None):
    global model,tok,emb,start,end,eos,drops
    folder=Path(local or snapshot_download(MODEL,revision=REV,allow_patterns=['*.json','*.txt','*.safetensors','README.md']))
    print('Checkpoint files:',[p.name for p in folder.iterdir()])
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model,info=GPT2LMHeadModel.from_pretrained(folder,attn_implementation='eager',torch_dtype=T.float32,
        use_safetensors=True,output_loading_info=True,local_files_only=True)
    check(not info['missing_keys'] and not info['unexpected_keys'],str(info)[:1000])
    model=model.eval().to(DEV)
    emb=model.get_input_embeddings()
    eos=tok.eos_token_id
    def marker(word):
        candidates=[i for s,i in tok.get_vocab().items() if word in s.lower() and 'latent' in s.lower()]
        check(len(candidates)==1,'Inspect marker IDs: '+str(tok.get_added_vocab()))
        return candidates[0]
    start,end=marker('start'),marker('end')
    print('Markers',start,end,eos,tok.get_added_vocab())
    check(model.config.n_embd==WIDTH and all(p.dtype==T.float32 for p in model.parameters()),'FP32 / dimension')
    drops=[m for m in model.modules() if isinstance(m,T.nn.Dropout)]
    check(len(drops)==1+3*model.config.n_layer,'Expected eager GPT2 dropout modules')
    for m in drops: m.p=DROP
def ids(x): return T.tensor(x,device=DEV,dtype=T.long)
def enc(s): return tok.encode(s,add_special_tokens=False)
def prompt(r): return enc(r['question'].strip()+'\n')
def target(r):
    x=enc(MARK+' '+str(r['gold_answer']).strip())
    check(x[:len(enc(MARK))]==enc(MARK),'marker boundary')
    return x+[eos]
def parse(s):
    s=s.strip()
    if not re.fullmatch(r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+|\d+/\d+)',s): return None
    try: return str(Fraction(s.replace(',','')))
    except (ValueError,ZeroDivisionError): return None
def logits(x): return model.lm_head(x)
def step(x,c,mask):
    mask=T.cat([mask,mask.new_ones((len(mask),x.size(1)))],1)
    pos=(mask.cumsum(1)-1).clamp_min(0)[:,-x.size(1):]
    out=model.transformer(inputs_embeds=x,past_key_values=c,attention_mask=mask,position_ids=pos,use_cache=True)
    return out.last_hidden_state,out.past_key_values,mask
def prefix(rows,n,stochastic):
    q=[prompt(r) for r in rows]; L=max(map(len,q))
    mask=ids([[0]*(L-len(a))+[1]*len(a) for a in q])
    tokens=ids([[eos]*(L-len(a))+a for a in q])
    model.eval()
    c=model.transformer(input_ids=tokens,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=True).past_key_values
    check(isinstance(c,tuple),'Use pinned transformers with immutable tuple caches')
    c=tuple(tuple(v.repeat_interleave(n,0) for v in pair) for pair in c)
    mask=mask.repeat_interleave(n,0)
    x=emb(ids([[start]]*len(mask))); h=[]
    for m in drops: m.train(stochastic)
    try:
        for _ in range(THOUGHTS):
            x,c,mask=step(x,c,mask); h.append(x)
    finally: model.eval()
    _,c,mask=step(x,c,mask)
    return T.cat(h,1),c,mask
def begin(c,mask):
    x,c,m=step(emb(ids([[end]]*len(mask))),c,mask)
    return logits(x[:,0]),c,m
def score(z,y):
    w=z.argmax(-1); zw=z.amax(-1)
    zy=z.gather(-1,y[...,None]).squeeze(-1)
    norm=z.logsumexp(-1)
    alt=(2*z).scatter_(-1,w[...,None],-T.inf).logsumexp(-1)*.5
    ls=T.where(w==y,0.,2*zy-zw-alt).clamp_max(0.)
    return T.stack([zy-norm,zw,zy,((2*z).logsumexp(-1)*.5-norm).exp(),(alt-norm).exp(),ls,ls.exp()],-1)
def greedy(z,c,m,audit):
    tokens=[]; lp=[]; hist=[]; done=T.zeros(len(z),device=DEV,dtype=T.bool)
    for t in range(LIMIT):
        if audit: hist.append(z)
        a=z.argmax(1)
        tokens.append(a); lp.append(z.amax(1)-z.logsumexp(1))
        done|=a==eos
        if done.all() or t==LIMIT-1: break
        x,c,m=step(emb(a[:,None]),c,m); z=logits(x[:,0])
    return T.stack(tokens,1),T.stack(lp,1),hist
def close(a,b):
    T.testing.assert_close(a,b,atol=5e-4,rtol=2e-5)
def teacher(y,z,c,m,hist):
    x,_,_=step(emb(y[:,:-1]),c,m)
    allz=T.cat([z[:,None],logits(x)],1)
    if hist:
        shared=T.ones(len(y),device=DEV,dtype=T.bool)
        for t in range(y.size(1)):
            close(z,allz[:,t])
            if t<len(hist):
                close(hist[t][shared],z[shared])
                shared &= (hist[t].argmax(-1)==y[:,t]) & (y[:,t]!=eos)
            if t+1<y.size(1):
                x,c,m=step(emb(y[:,t:t+1]),c,m); z=logits(x[:,0])
    return score(allz,y)
def reference(r):
    # Independent, uncached, full-prefix deterministic recurrence.
    model.eval()
    x=emb(ids([prompt(r)+[start]])); hs=[]
    for _ in range(THOUGHTS):
        v=model.transformer(inputs_embeds=x,use_cache=False).last_hidden_state[:,-1:]
        hs.append(v); x=T.cat([x,v],1)
    x=T.cat([x,emb(ids([[end]]))],1); a=[]
    for _ in range(LIMIT):
        i=int(logits(model.transformer(inputs_embeds=x,use_cache=False).last_hidden_state[:,-1]).argmax())
        a.append(i)
        if i==eos: break
        x=T.cat([x,emb(ids([[i]]))],1)
    return T.cat(hs,1),a
def fmt(s):
    return 'fraction' if '/' in s else 'decimal' if '.' in s else 'integer'
@T.inference_mode()
def batch(rows,n=32,stochastic=True,audit=False):
    h,c,m=prefix(rows,n,stochastic)
    check(h.dtype==T.float32 and c[0][0].dtype==T.float32,'precision')
    z,k,p=begin(c,m)
    gen,lp,hist=greedy(z,k,p,audit)
    if audit:
        zz,k,p=begin(c,m); close(zz,z)
    ref=[target(r) for r in rows for _ in range(n)]
    L=max(map(len,ref))
    y=ids([a+[eos]*(L-len(a)) for a in ref])
    stats=teacher(y,z,k,p,hist).cpu().numpy()
    H=h.cpu().numpy()
    check(np.isfinite(H).all() and np.isfinite(stats).all(),'nonfinite')
    meta=[]
    for i,(a,l,b) in enumerate(zip(gen.tolist(),lp.tolist(),ref)):
        r=rows[i//n]; g=str(r['gold_answer']).strip()
        stop=eos in a; cut=a.index(eos) if stop else len(a)
        raw=tok.decode(a[:cut],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        s=raw.split('#')[-1].strip(); v=parse(s)
        check(parse(g)!=None,'gold '+g)
        ok=v==parse(g)
        t=stats[i,len(enc(MARK)):len(b)]
        val=1. if ok else min(1-EPS,float(np.exp(t[:,5].mean())))
        check(0<=val<=1 and (val==1)==ok and np.isfinite(l).all(),'invalid score')
        row=dict(question_id=r['question_id'],family_id=r['family_id'],attempt=i%n,seed=0,split='train',
            key=f"train/0/{r['question_id']}/{i%n}",gold=g,raw=raw,parsed=s.replace(',',''),canonical=v,
            correct=ok,score=val,string_match=s.replace(',','')==g.replace(',',''),
            format_mismatch=v!=None and fmt(g)!=fmt(s),equivalent_spelling=ok and s!=g,
            missing_marker=MARK not in raw,repeated_marker=raw.count(MARK)>1,invalid=v==None,
            truncated=not stop,early_eos=stop and not s,generated_ids=a[:cut+int(stop)],
            generated_logp=l[:cut+int(stop)],length=cut,ref_ids=b,score_start=len(enc(MARK)),
            confidence=float(np.exp(np.asarray(l[:cut],dtype='f')).mean()) if cut else 0.,
            sequence_logp=float(sum(l[:cut+int(stop)])),latent_sha=sha(H[i].tobytes()))
        row.update(zip(['ref_logp','max_logits','ref_logits','p_norm','alternatives_norm','token_logs','token_scores'],t.T.tolist()))
        meta.append(row)
    return H,meta

def verify(d,config):
    try:
        man=json.loads((d/'manifest.json').read_text())
        if man['config']!=config or not man['complete']: return False
        for name in ['latents.npy','metadata.parquet']:
            if sha((d/name).read_bytes())!=man['hash'][name]: return False
        h=np.load(d/'latents.npy',mmap_mode='r')
        rows=pq.read_table(d/'metadata.parquet').to_pylist()
        keys=[f"train/0/{q}/{i}" for q in config['ids'] for i in range(config['n'])]
        return (h.shape==(len(keys),THOUGHTS,config['width']) and h.dtype==np.float32 and
            [r['key'] for r in rows]==keys and len(set(keys))==len(keys) and
            all(i==r['row'] and sha(h[i].tobytes())==r['latent_sha'] for i,r in enumerate(rows)))
    except (OSError,ValueError,KeyError,TypeError,IndexError): return False
def shard(d,rows,n,B,run):
    seed=int(sha(b'0/train/0')[:8],16)
    config=dict(ids=[r['question_id'] for r in rows],width=model.config.n_embd,n=n,B=B,seed=seed,run=run)
    if verify(d,config): return 'skipped'
    d.mkdir(exist_ok=True,parents=True)
    (d/'manifest.json').unlink(missing_ok=True)
    T.manual_seed(seed); hs=[]; rs=[]
    for i in range(0,len(rows),B):
        h,r=batch(rows[i:i+B],n)
        hs.append(h); rs.extend(r)
    for i,r in enumerate(rs): r.update(row=i,array='latents.npy',shard=d.name)
    np.save(d/'latents.npy',np.concatenate(hs))
    pq.write_table(pa.Table.from_pylist(rs),d/'metadata.parquet')
    save(d/'manifest.json',dict(config=config,complete=True,hash={f:sha((d/f).read_bytes()) for f in ('latents.npy','metadata.parquet')}))
    check(verify(d,config),'reload or alignment failure')
    return 'written'
def unit():
    check(parse('036.0')=='36' and parse('1/4')==parse('.25') and parse('4:45')==parse('1/0')==None,'parser')
    z=ids([[4,3,0],[4,3,3],[1,4,2],[1000,-1000,1]]).float()
    t=score(z,ids([1]*4))
    p=z.softmax(-1)
    close(t[:2,6],p[:2,1]/p[:2,0]*p[:2,1]/p[:2,1:].norm(dim=1))
    check(t[0,6]>t[1,6] and t[2,6]==1 and T.isfinite(t).all(),'score')
@T.inference_mode()
def checks(rows,run):
    unit()
    def sample(seed,on):
        T.manual_seed(seed)
        return batch(rows[:2],2,on,True)
    a,x=sample(0,False); b,y=sample(1,False)
    np.testing.assert_allclose(a,b,atol=5e-4)
    for i,r in enumerate(rows[:2]):
        h,t=reference(r)
        for j in [2*i,2*i+1]:
            close(T.from_numpy(a[j]),h[0].cpu())
            check(x[j]['generated_ids']==y[j]['generated_ids']==t,'uncached greedy mismatch')
    seen=set()
    hooks=[m.register_forward_hook(lambda m,*_:seen.add(id(m)) if m.training else None) for m in drops]
    try: a,x=sample(0,True)
    finally:
        for hook in hooks: hook.remove()
    check(len(seen)==len(drops) and not any(m.training for m in drops),'dropout activation')
    b,y=sample(0,True); c,_=sample(1,True)
    check(np.array_equal(a,b) and x==y,'same seed mismatch')
    check(not np.array_equal(a,c) and not np.array_equal(a[0],a[1]),'masks repeated')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'trial'
        def write(): return shard(d,rows[:2],2,2,run)
        check(write()=='written' and write()=='skipped','resume')
        prev=(d/'latents.npy').read_bytes()
        (d/'latents.npy').write_bytes(prev[:40])
        check(write()=='written' and (d/'latents.npy').read_bytes()==prev,'corruption recovery')
    return ['parser','score formula','determinism','uncached recurrence','dropout','seed replay','cache and shared logits','sequential vs parallel teacher forcing','row hashes','resume and corruption recovery']
def diagnostics(d,n):
    rs=pq.read_table(d/'metadata.parquet').to_pylist()
    h=np.load(d/'latents.npy')
    stats=[]
    for i in range(0,len(rs),n):
        a=rs[i:i+n]; votes=Counter(r['canonical'] for r in a if not r['invalid'])
        win=votes.most_common(1)[0][0] if votes else None
        dist=T.pdist(T.from_numpy(h[i:i+n].reshape(n,-1))).numpy()
        stats.append([a[0]['correct'],any(r['correct'] for r in a),win==parse(a[0]['gold']),len(votes),float(dist.mean()),float((dist==0).mean())])
    out=dict(zip(['first_attempt','pass_at_32','majority_first_tie','distinct_valid','mean_path_distance','identical_pair_rate'],np.mean(stats,0).tolist()))
    for k in ['correct','invalid','missing_marker','repeated_marker','equivalent_spelling','format_mismatch','truncated','early_eos']:
        out[k]=sum(r[k] for r in rs)/len(rs)
    for k in ['fraction','decimal']:
        out[k]=sum(not r['invalid'] and fmt(r['parsed'])==k for r in rs)/len(rs)
    vals=[r['score'] for r in rs if not r['correct']]
    out['wrong_count']=len(vals)
    out['wrong_below_1e-6']=sum(v<1e-6 for v in vals)
    out['wrong_histogram_edges_0_to_1_step_0.2']=np.histogram(vals,bins=5,range=(0,1))[0].tolist()
    check(out['mean_path_distance']>0,'No diversity')
    return out
def run(local=None):
    report={'status':'INCOMPLETE'}
    try:
        rows=data()
        check(DEV=='cuda','Enable Kaggle GPU')
        load_model(local)
        cfg=dict(github_commit=COMMIT,model=MODEL,revision=REV if not local else 'local-unverified',train_sha=TRAIN,
            code_sha=sha(Path(__file__).read_bytes()),gpu=T.cuda.get_device_name(),torch=str(T.__version__),
            transformers=transformers.__version__,dtype='float32',tf32=False,dropout=DROP,marker=MARK,
            prompt='stripped question + newline',max_tokens=LIMIT,seed=0,thoughts=THOUGHTS)
        report['config']=cfg
        report['passed']=checks(rows,cfg)
        print(report['passed'])
        # Optional trusted greedy completions, token IDs including EOS.
        files=list(Path('/kaggle/input').rglob('deterministic_baseline.json'))
        report['external_original_notebook_parity']='pending independent baseline'
        if files:
            expected=json.loads(files[0].read_text())
            pairs=[r for r in rows if r['question_id'] in expected]
            check(len(pairs)>=2,'Need two overlapping deterministic baseline rows')
            for r in pairs:
                _,a=batch([r],1,False)
                check(a[0]['generated_ids']==expected[r['question_id']],'baseline mismatch '+r['question_id'])
            report['external_original_notebook_parity']=f'passed {len(pairs)} examples'
        report['benchmarks']=[]
        for B in (1,2,4,8,16):
            gc.collect(); T.cuda.empty_cache(); T.cuda.reset_peak_memory_stats()
            try:
                T.cuda.synchronize(); t=time.perf_counter()
                for _ in range(2): batch(rows[:B],N)
                T.cuda.synchronize()
                speed=64*B/(time.perf_counter()-t)
                report['benchmarks'].append(dict(attempts=N*B,per_sec_without_disk=speed,
                    peak_GB=T.cuda.max_memory_allocated()/1e9))
                print(report['benchmarks'][-1])
            except T.cuda.OutOfMemoryError:
                print('OOM at',N*B); report['oom_at']=N*B; break
        gc.collect(); T.cuda.empty_cache()
        safe=[b for b in report['benchmarks'] if b['peak_GB']*1e9 < .75*T.cuda.get_device_properties(0).total_memory]
        check(safe,'No safe batch. Reduce attempts per microbatch.')
        options=sorted(safe,key=lambda b:-b['per_sec_without_disk'])
        d=ROOT/'train_seed0_shard000'
        for b in options:
            try:
                B=b['attempts']//N
                print('Pilot questions per batch',B,flush=True)
                T.cuda.reset_peak_memory_stats(); T.cuda.synchronize(); t=time.perf_counter()
                status=shard(d,rows,N,B,cfg)
                T.cuda.synchronize(); elapsed=time.perf_counter()-t
                break
            except T.cuda.OutOfMemoryError:
                print('Retry smaller batch')
        else: raise RuntimeError('Pilot OOM')
        report.update(batch_questions=B,storage=status,peak_GB=T.cuda.max_memory_allocated()/1e9)
        if status=='written':
            report.update(seconds=elapsed,per_sec=3200/elapsed,estimated_hours=509248*elapsed/3200/3600)
        report['bytes']=sum(p.stat().st_size for p in d.iterdir())
        report['metrics']=diagnostics(d,N)
        report['examples']=[{k:r[k] for k in ('question_id','raw','gold','correct','score')} for r in pq.read_table(d/'metadata.parquet').to_pylist()[::320]]
        report['status']='INTERNAL_CHECKS_PASSED_REVIEW_REQUIRED'
        print(json.dumps(report,indent=2))
    except Exception:
        report['error']=traceback.format_exc()[-3000:]
        raise
    finally:
        save(ROOT/'pilot_report.json',report)
        print('Share',ROOT/'pilot_report.json')
