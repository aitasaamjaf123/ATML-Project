"""ATML Phase 1. FP32 production."""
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

ROOT=Path('phase_01')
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
        blobs={'configs/experiment_config.json': '643ec3216c37ab057507f9eb0be1e0e51c3b3821', 'datasets/development.jsonl': 'c4b911704fdaa6cfcfc32a517ada4b18d3381e04', 'datasets/gradient_audit.jsonl': 'b4e078cefd248acab8dfbf49f4f5c8a0b48da1e9', 'datasets/gradient_calibration.jsonl': '059e6c3e798a2b04e8ab293de33b6fe89391b993', 'datasets/test.jsonl': '76eb5f1f9213f69eba02c5816ad695ccefb9eca5', 'datasets/train.jsonl': '30310a5242a6a750ab76e8828d32c00d2019abb6', 'datasets/transfer.jsonl': 'f0be4a783bf493e26a99f7af2656a02cabf026ad', 'manifests/dataset_checksums.json': 'da2b0122fd7826c2bc2a0005507b06d2f807630c'}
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
    rows={'train':records(train)}
    for split,size in [('development',300),('transfer',200),('test',1319)]:
        a=list(map(json.loads,verified(f'datasets/{split}.jsonl').splitlines()))
        check(len(a)==size and len({r['question_id'] for r in a})==size and all(r['experiment_split']==split for r in a),split)
        rows[split]=a
    check(gen['evaluation_seeds']==[0,1,2] and gen['evaluation_attempts']==64,'eval protocol')
    check(all(parse(str(r['gold_answer'])) is not None for a in rows.values() for r in a),'unparsed gold')
    check(len({' '.join(r['question'].casefold().split()) for a in rows.values() for r in a})==6819,'question overlap')
    save(ROOT/'phase_00_config.json',cfg)
    print('Verified GitHub Phase 0:',COMMIT,MODEL,REV,sum(map(len,rows.values())),'questions',N,'attempts',DROP,'dropout')
    return rows
def records(b):
    a=list(map(json.loads,b.splitlines()))
    check(len(a)==5000 and len({r['question_id'] for r in a})==5000 and all(r['experiment_split']=='train' for r in a),'train split')
    return a
def load_model(local=None):
    global model,tok,emb,start,end,eos,drops
    from transformers import GPT2Config,GPT2TokenizerFast
    pins={'sources': {'orm/weights/step_000000.pt': '4cc701027c3b25415f6309d59114d62b5059d78626840f4f418ee8e3539ef029', 'prm/weights/step_000000.pt': '82f2808daf98a08b2f142986034b2399b9b4e7b9af2bd75130c3201b118c1a99'}, 'tensor_sha256': '7ed92a368011ac289cd94fff804aac9a944c2fd3c33ee4fd4fd25f715dd8ee24', 'weight_sha256': 'ac7e0ae4e94d6c2a83378e4b592e5395ca1a62211931b2046ae308e77a71386a', 'tokenizer': {'added_tokens.json': 'dec19568b3d295b26d41a187a01a146d46941426b950362b7bcb1598710bd58c', 'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5', 'special_tokens_map.json': '8bcf4e58d0970bbcb3b111a4c1e297c082fbf61253b14b3c0c8f2972ccb61ba4', 'tokenizer.json': '3f05aa357d9ed8704c7cf6b85cf9ef279f3b55b8cbf0f597286c262db4c2e44d', 'tokenizer_config.json': 'c925aed007be7b5abb7f501588b28a584297cd3d931c8f321aef8049c83c30d4', 'vocab.json': '3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7'}, 'revision': '95f2a10c456afd37129fd1e11eea1db4415223ac', 'format': 'R3 GPT-2 backbone only. Original container hash does not apply.', 'replay': 'coconut__valid__p0.10__s0__n64', 'manifest_sha256': 'a0a8feb8e162b7b8772a7d725a73d55889ccc262e6fd948acb1b9abf9e7e29a1'}
    check(REV==pins['revision'],'Phase 0 revision mismatch')
    candidates=[Path(local)] if local else list(Path('/kaggle/input').rglob('pytorch_model.bin'))
    for f in candidates:
        if f.stat().st_size!=497815155: continue
        with f.open('rb') as fh:
            if hashlib.file_digest(fh,'sha256').hexdigest()==pins['weight_sha256']: break
    else: raise FileNotFoundError('Attach the recovered 497815155-byte pytorch_model.bin as a private Kaggle input. No matching SHA-256 found.')
    folder=Path('pilot_tokenizer')
    for k,v in pins['tokenizer'].items(): check(sha((folder/k).read_bytes())==v,'Tokenizer '+k)
    tok=GPT2TokenizerFast.from_pretrained(folder,local_files_only=True)
    sd=T.load(f,map_location='cpu',weights_only=True)
    digest=hashlib.sha256()
    for name,t in sorted(sd.items()):
        check(t.dtype==T.float32,'Non-FP32 weight')
        digest.update(json.dumps([name,list(t.shape),'float32']).encode()+bytes([10]))
        digest.update(t.contiguous().numpy().tobytes())
    check(len(sd)==148 and digest.hexdigest()==pins['tensor_sha256'],'Wrong backbone')
    model=GPT2LMHeadModel(GPT2Config(vocab_size=50260,n_positions=1024,n_embd=768,n_layer=12,n_head=12,attn_implementation='eager'))
    sd['lm_head.weight']=sd['transformer.wte.weight']
    model.load_state_dict(sd,strict=True)
    model.tie_weights()
    del sd
    print('Verified recovered R3 backbone and tokenizer',f)
    model=model.eval().to(DEV)
    emb=model.get_input_embeddings()
    eos=tok.eos_token_id
    def marker(word):
        candidates=[i for s,i in tok.get_vocab().items() if word in s.lower() and 'latent' in s.lower()]
        check(len(candidates)==1,'Inspect marker IDs: '+str(tok.get_added_vocab()))
        return candidates[0]
    start,end=marker('start'),marker('end')
    check((start,end,tok.convert_tokens_to_ids('<|latent|>'),eos)==(50257,50258,50259,50256),'Token IDs')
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
        keys=[f"{config['split']}/{config['pool']}/{q}/{i}" for q in config['ids'] for i in range(config['n'])]
        return (h.shape==(len(keys),THOUGHTS,config['width']) and h.dtype==np.float32 and
            [r['key'] for r in rows]==keys and len(set(keys))==len(keys) and
            all(i==r['row'] and r['attempt']==i%config['n'] and r['question_id']==config['ids'][i//config['n']] and r['seed']==config['pool'] and r['split']==config['split'] and 0<=r['score']<=1 and (r['score']==1)==r['correct'] and sha(h[i].tobytes())==r['latent_sha'] for i,r in enumerate(rows)))
    except (OSError,ValueError,KeyError,TypeError,IndexError,EOFError): return False
def shard(d,rows,n,B,run,split="train",pool=0,index=0,prior=None):
    seed=int(sha(f'{pool}/{split}/{index}'.encode())[:16],16)
    config=dict(split=split,pool=pool,index=index,ids=[r['question_id'] for r in rows],width=model.config.n_embd,n=n,B=B,seed=seed,run=run)
    if verify(d,config): return 'skipped'
    d.mkdir(exist_ok=True,parents=True)
    (d/'manifest.json').unlink(missing_ok=True)
    if prior is not None and verify(prior,config):
        for name in ('latents.npy','metadata.parquet','manifest.json'):
            shutil.copyfile(prior/name,d/name)
        check(verify(d,config),'restore failed')
        return 'restored'
    T.manual_seed(seed); hs=[]; rs=[]
    for i in range(0,len(rows),B):
        h,r=batch(rows[i:i+B],n)
        hs.append(h); rs.extend(r)
    for i,r in enumerate(rs):
        r.update(split=split,seed=pool,key=f"{split}/{pool}/{r['question_id']}/{r['attempt']}",row=i,array='latents.npy',shard=d.name)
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
from types import SimpleNamespace
from atml_ref.gpt2 import FastGPT2
from atml_ref.sampling import coconut_rollout
@T.inference_mode()
def parity(rows):
    # Rebuild partner model with the same checkpoint, separate attention/cache implementation.
    old=FastGPT2.from_hf_state_dict({k:v.cpu() for k,v in model.state_dict().items()},n_head=model.config.n_head).to(DEV).eval()
    b=SimpleNamespace(model=old,start_id=start,end_id=end,eos_id=eos)
    checks=[]
    for i in range(0,len(rows),4):
        part=rows[i:i+4]
        ref=coconut_rollout(b,[tok.encode(r['question']+'\n',add_special_tokens=False) for r in part],1,0.,None,max_new=LIMIT)
        h,rs=batch(part,1,False)
        a=ref['thoughts'].cpu().numpy()
        for j,r in enumerate(rs):
            orig=ref['ids'][j,:int(ref['ntok'][j])].tolist()
            err=float(np.linalg.norm(h[j]-a[j])/max(np.linalg.norm(a[j]),1e-12))
            checks.append(dict(qid=r['question_id'],partner=orig,production=r['generated_ids'],
                relative_l2=err,match=orig==r['generated_ids'] and err<=0.001))
    bad=[x for x in checks if not x['match']]
    result=dict(questions=len(rows),failures=len(bad),max_relative_l2=max(x['relative_l2'] for x in checks),
                tolerance=0.001,dropout=0,precision='FP32',records=checks)
    save(ROOT/'baseline_parity.json',result)
    check(not bad,'Partner parity failed. See baseline_parity.json. First mismatch: '+str(bad[:1]))
    return {k:v for k,v in result.items() if k!='records'}

def plan(data):
    for split,rows in data.items():
        n=32 if split=='train' else 64
        for pool in ([0] if split=='train' else [0,1,2]):
            for index,i in enumerate(range(0,len(rows),100)):
                yield split,pool,index,rows[i:i+100],n,128//n,Path(split)/f'seed_{pool}'/f'shard_{index:03}'
def run(local=None,previous=None):
    report=dict(status='PREFLIGHT')
    report_path=ROOT/'production_report.json'
    try:
        check(DEV=='cuda','Enable GPU')
        check(transformers.__version__=='4.46.3','Restart in a clean Kaggle session')
        data_all=data()
        load_model(local)
        cfg=dict(commit=COMMIT,model=MODEL,revision=REV,backbone='recovered R3',precision='FP32',
                 torch=str(T.__version__),transformers=transformers.__version__,gpu=T.cuda.get_device_name(),
                 code=sha(Path(__file__).read_bytes()),reference={k:sha(Path('atml_ref',k).read_bytes()) for k in ['gpt2.py','sampling.py']},
                 thoughts=THOUGHTS,dropout=DROP,limit=LIMIT,marker=MARK,tf32=False)
        report['config']=cfg
        train=data_all['train']
        report['checks']=checks(train,cfg)
        print('Internal checks passed',flush=True)
        report['baseline']=parity(train[:100])
        print('Partner parity passed',report['baseline'],flush=True)
        gc.collect(); T.cuda.empty_cache()
        jobs=list(plan(data_all))
        check(len(jobs)==107 and sum(len(r)*n for _,_,_,r,n,_,_ in jobs)==509248,'plan')
        previous=Path(previous) if previous else None
        if previous: check(previous.is_dir() and previous.resolve()!=ROOT.resolve(),'Invalid previous output path')
        needed=sum(len(rows)*n*19000 for *_,rows,n,B,path in jobs if not (ROOT/path/'latents.npy').exists())
        check(shutil.disk_usage(ROOT).free>needed+500_000_000,'Insufficient disk for remaining shards')
        report.update(status='GENERATING',shards=[],counts={})
        save(report_path,report)
        started=time.monotonic()
        for split,pool,index,rows,n,B,path in jobs:
            d=ROOT/path
            status=shard(d,rows,n,B,cfg,split,pool,index,previous/path if previous else None)
            manifest=d/'manifest.json'
            report['shards'].append(dict(path=str(path),rows=n*len(rows),status=status,manifest_sha=sha(manifest.read_bytes())))
            report['counts'][split]=report['counts'].get(split,0)+n*len(rows)
            report['seconds']=round(time.monotonic()-started,2)
            save(report_path,report)
            print(f"{len(report['shards'])}/107 {path} {status} | {report['seconds']}s",flush=True)
        report['status']='VALIDATING'
        for job,entry in zip(jobs,report['shards']):
            split,pool,index,rows,n,B,path=job
            d=ROOT/path; f=d/'manifest.json'
            check(sha(f.read_bytes())==entry['manifest_sha'],'manifest changed')
            c=json.loads(f.read_text())['config']
            check(c['ids']==[r['question_id'] for r in rows] and c['run']==cfg and c['n']==n and
                  (c['split'],c['pool'],c['index'])==(split,pool,index) and verify(d,c),str(path))
        check(report['counts']==dict(train=160000,development=57600,transfer=38400,test=253248),'final totals')
        report.update(status='COMPLETE',trajectories=sum(report['counts'].values()),peak_allocated_GB=T.cuda.max_memory_allocated()/1e9)
        print('COMPLETE',report['counts'],flush=True)
    except Exception:
        report['failed_stage']=report['status']
        report.update(status='FAILED',error=traceback.format_exc()[-3000:])
        raise
    finally:
        save(report_path,report)
        with zipfile.ZipFile('phase_01_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in ROOT.rglob('*.json'): z.write(f)
