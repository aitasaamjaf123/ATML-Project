"""ATML Phase 7 | Offline geometric ranking, 7.1 through 7.14.
Run python phase_07.py --phase4 /path/to/phase_04_report.json
The embedded development directions are data. No previous notebook is imported.
"""
import base64, zlib, argparse
from pathlib import Path
import hashlib, json, time, zipfile, tempfile, gc, shutil, os
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, t as student_t
from threadpoolctl import threadpool_limits

COUNTS={'train':160000,'development':57600,'transfer':38400,'test':253248}
SPLITS=('development','train','transfer')
REG_SHA='990f566fd98bc8cc93dff69f209348b0820e4c9bc73172dfd56041d414381e9c'
P1_SHA='aad857a08fe615aa1bb4a53e3f09444c4c632358a07c86ab9a018f38a77a66ec'
P2_SHA='18966e44949da602f0b136fe5b7054f683928f259b68d813c7417bb90e95748f'
P4_SHA='a4c7641e925a9205c5bd79e9a6d2da9542c09d14f377b9c56fe11d19337fa3e5'
BASE_SHA='25c881413c701dad0cb60fbe87f902139f8eb6f75b396e1b3e9c7477d458b85d'
FILES=('primary_features.parquet','extended_features.parquet','metadata.parquet')
FIELDS=['key','question_id','family_id','split','seed','attempt','correct','canonical','confidence','invalid','score']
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

def mean(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan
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

    def qmean(self,g):
        finite=np.isfinite(g)
        sums=np.bincount(self.qi[finite],weights=np.asarray(g)[finite],minlength=self.nq)
        nums=np.bincount(self.qi[finite],minlength=self.nq)
        return np.divide(sums,nums,out=np.full(self.nq,np.nan),where=nums>0)
    def macro(self,g):return mean(self.qmean(g))
    def stats(self,g,null=0.0):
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
        meta=pq.ParquetFile(d/FILES[2]).read(columns=FIELDS).slice(0,size).to_pandas()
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


# Phase 5 development ranking, fixed before this analysis.
EXPECTED={'development32': {'correct': 9110, 'scores': np.float64(0.41120602782894017), 'top1': '335225c73467d4bbaf6691a7437fcaee887a795ecff116b7810806022511634f', 'pools': 900, 'kinds': {'all_wrong': 501, 'mixed': 234, 'all_correct': 165}}, 'development64': {'correct': 18307, 'scores': np.float64(0.412344633080783), 'top1': 'e75fdb884139b6d67ea4b4869f6723e1c0bf493561de46904b2b0a3acd82b965', 'pools': 900, 'kinds': {'all_wrong': 485, 'mixed': 262, 'all_correct': 153}}, 'train32': {'correct': 125156, 'scores': np.float64(0.8630739716520791), 'top1': '688cd1c2ee1c6f09c1dffca3f86c8ec225649ebab6dae566aff7098056a4a376', 'pools': 5000, 'kinds': {'all_correct': 3091, 'mixed': 1343, 'all_wrong': 566}}, 'transfer32': {'correct': 7569, 'scores': np.float64(0.4916507170811775), 'top1': '62af75c09236b7e0e8bc7cfeec622f6915bc64822aa52addf22c3ec71d64cbd3', 'pools': 600, 'kinds': {'all_wrong': 273, 'mixed': 192, 'all_correct': 135}}, 'transfer64': {'correct': 15189, 'scores': np.float64(0.4922560164848977), 'top1': '63d8a364adbd196d620a6dbbed502f370a3ba37aae9876bac2ef1c46c8c8d004', 'pools': 600, 'kinds': {'all_wrong': 264, 'mixed': 216, 'all_correct': 120}}}
FROZEN_SHA='9b3573dcc249f8f82425c66123f2012b89a2beb3dad57c9457a98f7e79857bc3'
FROZEN_DATA=(
    'eNqlfVty3ciS5H+vou1+t8yUgQCq1NuYBchYfFTRWiI1FFV977T13oeiJJJAxsPd8Vml8DyJQ/fjGUik43/+7d///R+f76+u//Gf'
    '//6PLw/3V98uH2/v7/7xH9///9f7bw+Xz/9ydf339af7L5+v7x5//NPni9u7j398u/rz+vHp3xd7/p8P13/efn18+NfHr39d2Lp9'
    'B3748P5m3babqw+//3H5++Xlh+Xq5mb7cGPvPyz++x/vf7f313754Y/L35bxm13dXK3bex9XPnz5fVx/uPzxaV/+uvh67R8frr/c'
    'Pzy+Gf3CL3/b/KnO1osP9n69XP+4+u3D9YeL7cquLj6sbpfvP1wNv1l+++2PD5frdnM9xtX4sCy/3Vws1+vPy7z98+7r03D/8/Qf'
    'T//5f95//Ph4/3jx6ePV09Vc3D1/A+M/Xv/x7vrx+z99+XRxef38jez/+ekbuLj986/Hu+uvXw//9P1LvLx9/NfHJ9TD/Zd/Pf3z'
    'u7f/fvHpaSo/h9z9w+X95y8Xl9GQTwM+zfTr5/v7x79+/vMe+e3h74vHbw/Xx394urTH64+fLx4fbv+ZzedHzfXNzfUTK/6+/vhw'
    'cfdf09V+L7m4u/16/2uI3cc/jXz9cH01f1BYVX7US1X6aZ/v/37+i9Sf9lJVftpL1e7TXr+eUbFk1CwZE0t24wY0efvPb1ny9v8n'
    'JBkNSUZGkpGSZC7Jv8oRcmT/8T1JBkSSkZFk93EASwbEktGzxCqWWM0Sy39LrCaJJSSxlCTWkMQyklhPEutJYg1JDCKJQSSxniQG'
    'kcQgklhPkqUiyVKTZMlJstQkWRKSLClJloYkS0aSpSfJ0pNkaUiyQCRZIJIsPUkWiCQLRJKlJ4lXJPGaJJ6TxJtViScs8ZQl3rDE'
    'M5Z4zxLvWeINSxxiiUMs8Z4lDrHEIZZ4z5K1Yslas2TNWbI2LFkTlqwpS9aGJWvGkrVnydqzZG1YskIsWSGWrD1LVoglK8SStWfJ'
    'VrFkq1myFWvXraHJltBkS2myNTTZMppsPU22niZbQ5MNoskG0WTrabJBNNkgmmwtTZ767O9z+S/7/ePNp4vHgjNTZUGgqTZj01RY'
    'LGam2ohmU1HMuamsIuA8ZsTG4JpLaib16R8zqQf/rD2Dcwg+pYbbU31P9ByCzwqXwH9ffyfp039AMnitxqTwWp9YcFiLKeK1vlHF'
    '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'
    'B4DaGyztOYb6EgQbNM0GTbBB02zQNBs03gZNsUHTbBDeaaAPL1S4ZsHJbTbQJxfKT4JMkN5wUM4t9FDMTeyUB9opDzTZA+2UB9op'
    'DzTFA6mNB+SoQgcBzJDce8COKWTFrUjJ7QfoiEL+5cDuqOxAMOcT0suh7plqmxDg6YQORSlQ24dgDyZ8ur77Oj7e3P7z6Vqal6zN'
    'pYXa5uJMZ3NlobC5OPLAuSoW1VxX+V0wauRy0ZWX3pYB0j91BkD/wr19FRhiVs2Scgb0+igwxMQITQCvP4rLQW20bw6Ni6sVY4zo'
    'dNK94CiuRfXSvNQo+0Zg3cAvMqpADBs4DTGvLWpwoeHEGE5OzDuKGlz1RULv85xLWzkh7++cK1ur6d7XOVdV8kHfzxmMmsuGeB9n'
    'Bmj+0Oj7N4NpgzLh3rdZYNCJodrg3qtZYPqJwVZDvD8zBpRWA7wus5l+pxPMapj3Yiajd5ohrYZ8/2UFYtjAaYi3GvL9ljGI0xPv'
    'NeR7LL+DDG9rjGlrDG5rjGlrDGprDGxrjGprDGtrjG1rjG1rjGprTGhrTGhrjG1rTGhrTGhrjG1rjGtrDGlrmg9ABAK9xDUGdEJB'
    'zMbovsbwvsaUvsaUvsbovsbEvsbEvsbAvqaZJCco1mxMaWwMb2yMaWwMbmyMaWwMamwMbGyMamwMa2yMbWyMbWyMamxMaGxMaGyM'
    'bWxMaGxMaGyMbWyMa2wMaWyaD0AEQpgN2tkY0dkY3dkY3tmY0tmY0tkY3dmY2NmY2NmY0tmY2NmY2NmY0tkseGezMJ3NAnc2C9PZ'
    'LFBns4CdzUJ1NgvW2SxsZ7Ownc1CdTaL0NksQmezsJ3NInQ2i9DZLGxns3CdzcJu2CzMhs3C9jUL3NcsRF+z0H3Ngvc1i9LXLEpf'
    's9B9zSL2NYvY1yxKX7OIfc0i9jWL0tcseF+zMH3NAvc1C9PXLFBfs4B9zUL1NQvW1yxsX7Owfc1C9TWL0NcsQl+zsH3NIvQ1i9DX'
    'LGxfs3B9zcJu2CzMhs3CdjUL3NUsRFez0F3Ngnc1i9LVLEpXs9BdzSJ2NYvY1SxKV7OIXc0idjWL0tU43tU409V41dXkhY2MHGpq'
    'HGxqnGpqHGtqnG1qnG1qnGpqXGhqXGhqnG1qXGhqXGhqnG1qnGtqnG1qnNqtcbarcbircaKrcbqrcbyrcaWrcaWrcbqrcbGrcbGr'
    'caWrcbGrcbGrcaWrcbyrcaarcbircaarcaircbCrcaqrcayrcbarcbarcaqrcaGrcaGrcbarcaGrcaGrcbarca6rcbarcWqzxtm2'
    'xuG2xom2xum2xvG2xpW2xpW2xum2xsW2xsW2xpW2xsW2xsW2xpW2ZsXbmpVpa1Z4s2Zl+poV6mtWsK9Zqb5mxfqale1rVravWam+'
    'ZhX6mlXoa1a2r1mFvmYV+pqV7WtWrq9Z2b5mZTZrVratWeG2ZiXampVua1a8rVmVtmZV2pqVbmtWsa1ZxbZmVdqaVWxrVrGtWZW2'
    'ZsXbmpVpa1a4rVmZtmaF2poVbGtWqq1ZsbZmZdualW1rVqqtWYW2ZhXampVta1ahrVmFtmZl25qVa2tWtq1Zmc2ale1qVrirWYmu'
    'ZqW7mhXvalalq1mVrmalu5pV7GpWsatZla5mFbuaVexqVqWr2fCuZmO6mg3drNmYpmaDmpoNbGo2qqnZsKZmY5uajW1qNqqp2YSm'
    'ZhOamo1tajahqdmEpmZjm5qNa2o2tqnZqM2aje1qtrKracbuxYJ7zYa3NZvS1mxKW7PRbc0mtjWb2NZsSluziW3NJrY1m9LWbHhb'
    'szFtzQa3NRvT1mxQW7OBbc1GtTUb1tZsbFuzsW3NRrU1m9DWbEJbs7FtzSa0NZvQ1mxsW7Nxbc3GtjUbtVuzsX3NVvY1zdi9WBiz'
    'gRubTWlsNqWx2ejGZhMbm01sbDalsdnExmYTG5uNbWy+3H+9fby9v/v49e+rt6u/77BCYDWsEFoNzARXowrh1cBQgDUkFmKDieTV'
    'QFoqg/iULSBeYU1PcRAvTl6k/NXD7c2jwPmfOIH0P5FJy9+gqpCaBhot0BoIx/tfIIb4vzAy848D0Ow5DiDRRyf/cQB1/iL9eeIr'
    'lKd/4pVfd4rgJLXL5VX+GYwSukVWg6N5Uy618kuShXpCoqo4T8jyhCBhKf5IshWWXwkQEWYCbfWZ4BCZJtB6GZaAGtVmqFKHGQhn'
    'ejdCT6FuBI1JBP27EeRLkMUAL8wypCSHeHGGT1cSBLJAy0CsIqBFWorqI8jxMfLQdHyMMCS2hZ/RBb9ea4dglaFoQlND26TMCKhB'
    'mWEc92nWY+u34HM4mcBruAwpsAlbxwWXdsLfTlmb7mqnhHtKskJ79XIzjr+pdoByDdcBTHReByTXgh3A6E22Awzuyo644FUfAEpp'
    'ZrIxmD4hG0Mll9TnZGOcuJATKhHuwx2xok7QJV8OFZXC3Zc7wnipkPfnJtwptZy5T5cOItPsnGDO3LNLB+GvRROLKhNJIKo0aFEI'
    'cmDv6TU7p813x97bg/dRAaxArXNiPynzMwI/Ke2TopaaOnqlWIDZNo9dLRZY9tYHtWIsgEQvWKwauY/Ueid96YiMojNObKv0BSQy'
    'inI50j1DZRlZ4TUNifcPqcVkBVRURN9LPLGkhIYRmUcuK6sxzkrp3O1FdXEZjqHKSBcQdbsRe3FPA+XlIgmFv/2ILjaz75G/Dckv'
    'OCu0RLizPwenfwjO/QScFv9p2VPd5JsHcZlblBMM7ScnINRQTij4CagJ2d+TnCBAVzlj2u5whnDdVo7HmpYcr9CGbLhyvDh5kfPU'
    'DccZJ7CeePBvRim0R28wzhCO9/CNxQAjM1+7oVgMINFHJ792E7EYgJs/T3yF8izZJZpTBCepjd8kbM8jFd8RfnOQOJ3U4Ei66EI9'
    'IVFVnCdkeUKQZLslrL8SIN5wdWswFEa0XOQyLAFBXRe5FMtA9ENOxHqMHwJ5xIlYk72jh9CvQdYDeR9PW51lWFoS9K07comWgVhN'
    'ELfrmIWaMIZCKeXRv1PrtXYItEnX12wTXpGEJgZeBqIpkNynWc/ce8PXcNH3xdxzU9ZxGZIm0Sktn1MxeYdNXNMVYOVr5lss6eG/'
    'EMo1XcrDfyGS7MPop/9CGNyaUfu4OUxpac49/lePodJL6nbOPf5Xj8FfiHA3Tn38L0YrUtFuzdHP/8UwXizkbbqTz/81g0g0k2/Z'
    'nXz+rxnkzLWc0IymFlUnxK08cms2ArKiEOTA3tpjnv8jA1QArMQx9laf/PwfHq5Cfrww9XPaPqlqqbUTHwCU14sFnOn6lCVjgcfv'
    'CyoPAAoLxwrIPqlALh61yeC3ROAF5DtpmHPXc0pC0q1D/RFAaDFJYdnbiMITgNKCsoTyOjp5WxFfV4rjCFo6d4vx9COA59aX4Riq'
    'jHQBadI54T2CXiSl8LchuUcA1RVnhRaZx9+WPPEI4JmVZzOCdAFn1X9a953ib++ubv++vfr2nYxP69fH8fMhwqcJ/3l3+/jt6q3M'
    '0+JXy2ZQD9ePF7d33/84d9cPf/4rhvy4Knhex3J0ZkfcPLfiK/vxnYMX/7OY/Mp+orivDJvXsZz+ytK5pV+ZMSwziWWmsMw4lpnI'
    'Mm5uPy+HIJlJJDOFZMaRzESScXN7vpyF4dgicWxROLZwHFtEji08xxaGY4vEsUXh2MJxbBE5tvAcc4ZjLnHMFY45xzEXOeY8x5zh'
    'mEscc86QXq6FIpmLJHPBLVeGZavEslVh2cqxbBVZtgprspWh2SrRbFV+ylaOZavIslVg2cawbJNYtiks2ziWbSLLNv63bGNItkkk'
    '2xSSbRzJNpFk1dyeMP/7b//7/wFXAEFN'
)

K_VALUES=(1,2,4,8,16,24,32)
SUBSETS=('all','wrong_only','all_wrong','mixed','mixed_wrong_only')

def frozen(reg):
    raw=zlib.decompress(base64.b64decode(FROZEN_DATA))
    ck(hashlib.sha256(raw).hexdigest()==FROZEN_SHA,'Damaged embedded directions')
    f=json.loads(raw)
    ck((f['mode'],f['source'],f['main_budget'],f['registry_sha256'],f['phase4_report_sha256'])==
       ('production','development',32,REG_SHA,P4_SHA),'Direction provenance')
    signs=f['signs']
    ck(list(signs)==reg['feature_columns'] and set(signs.values())=={-1,1},'Direction coverage')
    return signs,raw

def ratio(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)

def dot(a,b):
    return np.einsum('ij,ij->i',a,b,dtype=np.float64)

def differences(v):
    # Each entry is sign(v_i - v_j). Kept at pool level, never across questions.
    z=v[:,:,None]-v[:,None,:]
    np.sign(z,out=z)
    return z.astype(np.float32,copy=False)

def sq_pairs(a):
    return np.einsum('ijk,ijk->i',a,a)

class RankTarget:
    """Centered midranks times two are row sums of the pair-sign matrix.
    Masking both axes before summing recomputes ranks in the wrong subset.
    Tau-b is the cosine of the two pair-sign matrices, including ties as zeros.
    """
    def __init__(self,s,y):
        self.num=len(s)
        self.live=np.ptp(s,axis=1)>0
        self.mixed=y.any(1)&~y.all(1)
        self.aw=~y.any(1)
        self.mask=(~y[self.live]).astype('f')
        self.ds=differences(s[self.live])
        self.dw=self.ds*self.mask[:,:,None]*self.mask[:,None,:]
        self.targets=[]
        for m in [self.ds,self.dw]:
            r=m.sum(2)
            self.targets.append((m,r,dot(r,r),sq_pairs(m)))
        self.groups={}
        for label,sub,wrong in zip(SUBSETS,[np.ones(len(s),bool),~y.all(1),self.aw,self.mixed,self.mixed],
                                   [False,True,True,False,True]):
            count=(~y).sum(1) if wrong else np.full(len(s),s.shape[1])
            varies=np.zeros(len(s),bool)
            varies[self.live]=self.targets[int(wrong)][2]>0
            self.groups[label]=(sub,wrong,count,varies)

    def evaluate(self,x):
        dx=differences(x[self.live])
        result=[]
        for i,(ds,r,rr,ss) in enumerate(self.targets):
            if i:
                dx*=self.mask[:,:,None]
                dx*=self.mask[:,None,:]
            z=dx.sum(axis=2)
            rho=ratio(dot(z,r),np.sqrt(dot(z,z)*rr))
            tau=ratio(np.einsum('ijk,ijk->i',dx,ds),np.sqrt(sq_pairs(dx)*ss))
            out=np.full((2,self.num),np.nan)
            out[:,self.live]=rho,tau
            result.append(out)
        return result

class Intervals:
    """Batched family resampling. One weight per family, common across endpoints."""
    def __init__(self,g):
        self.g=g
        self.buffer=[]
    def add(self,row,key,values):
        g=self.g
        a=g.stats(values)
        row.update(prefixed(a,key+'_'))
        if g.weights is not None and a['clusters']>1:
            self.buffer.append((row,key,g.qmean(values)))
        if len(self.buffer)>=192:self.flush()
    def flush(self):
        if not self.buffer:return
        g=self.g
        q=np.column_stack([v for _,_,v in self.buffer])
        ok=np.isfinite(q)
        sums=np.zeros((g.nc,q.shape[1]),dtype='f')
        cnt=np.zeros_like(sums)
        np.add.at(sums,g.ci,np.where(ok,q,0).astype('f'))
        np.add.at(cnt,g.ci,ok.astype('f'))
        den=g.weights@cnt
        v=ratio(g.weights@sums,den)
        lo,hi=np.nanquantile(v,[.025,.975],axis=0)
        for i,(row,key,_) in enumerate(self.buffer):
            row[key+'_lo']=lo[i]; row[key+'_hi']=hi[i]
        self.buffer.clear()

class Budget:
    def __init__(self,g,n):
        self.g=g; self.n=n
        self.s=g.df.score.to_numpy(float).reshape(-1,g.n)[:,:n]
        self.y=g.y[:,:n]
        self.oracle=self.y.any(1)
        self.target=RankTarget(self.s,self.y)
        self.ks=sorted(set([k for k in K_VALUES if k<=n]+[n]))
        self.discount=1/np.log2(np.arange(n)+2)
        self.idcg=np.cumsum(np.sort(self.s,axis=1)[:,::-1]*self.discount,axis=1)
        self.rand_s=self.s.mean(1)
        self.rand_y=self.y.mean(1)
        self.rand_dcg=self.rand_s[:,None]*np.cumsum(self.discount)
        # Sampling without replacement from each realized candidate pool.
        wrong=(~self.y).sum(1)[:,None]
        self.rand_surv=1-np.cumprod(np.maximum(wrong-np.arange(n),0)/(n-np.arange(n)),axis=1)
        self.rand_first=np.where(self.oracle,(n+1)/(1+self.y.sum(1)),np.nan)
        self.seed_masks={int(k):g.seeds==k for k in np.unique(g.seeds)}
        t=rankdata(self.s.ravel()); self.pooled_target=t-t.mean()
        self.pooled_norm=np.sqrt(self.pooled_target@self.pooled_target)
        self.positive=self.idcg[:,-1]>0
        self.cond_q=int(np.isfinite(g.qmean(np.where(self.oracle,1.,np.nan))).sum())
        self.ndcg_q=int(np.isfinite(g.qmean(np.where(self.positive,1.,np.nan))).sum())
    def check(self,split):
        e=EXPECTED[split+str(self.n)]
        ck(len(self.s)==e['pools'] and self.y.sum()==e['correct'],'Phase 6 count mismatch')
        kinds=Counter(np.where(self.y.all(1),'all_correct',np.where(self.oracle,'mixed','all_wrong')))
        ck(dict(kinds)==e['kinds'],'Phase 6 group disagreement')
        ck(abs(self.s.mean()-e['scores'])<1.1e-7,'Phase 6 score mean disagreement')
    def corr(self,x,base,ci,records):
        vals=self.target.evaluate(x)
        paired={}
        for label,(sub,w,count,varies) in self.target.groups.items():
            rho,tau=np.where(sub,vals[int(w)],np.nan)
            valid=np.isfinite(rho); nv=int(valid.sum())
            ck(np.array_equal(valid,np.isfinite(tau)),'Rank eligibility mismatch')
            row=dict(base,subset=label,pools=int(sub.sum()),eligible=nv,
                     eligible_fraction=nv/sub.sum() if sub.any() else np.nan,
                     fewer_than_two=int((sub&(count<2)).sum()),
                     constant_score=int((sub&(count>=2)&~varies).sum()),
                     constant_feature_given_varying_score=int((sub&varies&~valid).sum()),
                     eligible_two=int((valid&(count==2)).sum()),eligible_attempts=int(count[valid].sum()),
                     mean_eligible_size=mean(count[valid]))
            for key,v in [('rho',rho),('tau_b',tau)]:
                ci.add(row,key,v)
                row['raw_'+key]=row[key+'_mean']*base['direction']
                for seed,mask in self.seed_masks.items():
                    row[f'seed_{seed}_'+key]=mean(v[mask])
                    row[f'seed_{seed}_eligible']=int(valid[mask].sum())
                paired[label+'_'+key]=v
            if label=='all':
                t=rankdata(x.ravel()); t-=t.mean()
                den=self.pooled_norm*np.sqrt(t@t)
                row['pooled_rho']=float(t@self.pooled_target/den) if den>0 else np.nan
            records.append(row)
        return paired

    def ranking(self,x,base,records):
        g=self.g; n=self.n
        # Only the signed feature enters sorting. Equal values keep earliest attempt.
        order=np.argsort(-x,axis=1,kind='stable')
        s=np.take_along_axis(self.s,order,axis=1)
        y=np.take_along_axis(self.y,order,axis=1)
        dcg=np.cumsum(s*self.discount,axis=1)
        hits=np.cumsum(y,axis=1)
        cs=np.cumsum(s,axis=1)
        first=np.where(self.oracle,1+np.argmax(y,axis=1),np.nan)
        ck(np.array_equal(hits[:,-1]>0,self.oracle) and np.allclose(cs[:,-1]/n,self.rand_s)
           and np.allclose(hits[:,-1]/n,self.rand_y),'Full-pool invariant failed')
        ck((dcg<=self.idcg+1e-10).all(),'NDCG above ideal')
        ep=dict(top1=y[:,0].astype(float),score1=s[:,0],first_correct=first)
        # Equal seed coverage is verified before pooling. Conditional means use g.macro.
        for k in self.ks:
            i=k-1; surv=hits[:,i]>0
            nd=ratio(dcg[:,i],self.idcg[:,i])
            r_nd=ratio(self.rand_dcg[:,i],self.idcg[:,i])
            r_surv=self.rand_surv[:,i]
            row=dict(base,k=k,questions=g.nq,pools=len(y),oracle=self.oracle.mean(),
                eligible_survival_questions=self.cond_q,eligible_survival_pools=int(self.oracle.sum()),
                ndcg_questions=self.ndcg_q,ndcg_pools=int(self.positive.sum()),zero_idcg=int((~self.positive).sum()),
                ndcg=g.macro(nd),precision=hits[:,i].mean()/k,mean_score=cs[:,i].mean()/k,
                survival=surv.mean(),conditional_survival=g.macro(np.where(self.oracle,surv,np.nan)),
                first_correct_rank=g.macro(first),random_first_rank=g.macro(self.rand_first),
                random_precision=self.rand_y.mean(),random_score=self.rand_s.mean(),random_ndcg=g.macro(r_nd),
                random_survival=r_surv.mean(),random_conditional_survival=g.macro(np.where(self.oracle,r_surv,np.nan)))
            records.append(row)
            if k==4:ep.update(ndcg4=nd,survival4=surv.astype(float),precision4=hits[:,i]/4,score4=cs[:,i]/4)
        curves=dict(base,mean_score=s.mean(0).tolist(),accuracy=y.mean(0).tolist(),
                    random_score=self.rand_s.mean(),random_accuracy=self.rand_y.mean())
        # Extreme-score diagnostics and influence of a single unusually large feature deviation.
        median=np.median(x,axis=1)
        diff=np.abs(x-median[:,None])
        extreme=np.argmax(diff,axis=1); rows=np.arange(len(x))
        mad=np.median(diff,axis=1)
        flag=(mad>0)&(diff[rows,extreme]>3.5*1.4826*mad)
        idx=np.where(order[:,0]==extreme,order[:,1],order[:,0])
        wrong=~y[:,0]
        out=dict(base,top_tie=(x[rows,order[:,0]]==x[rows,order[:,1]]).mean(),
                 top_bottom_score_gap=(s[:,0]-s[:,-1]).mean(),
                 top_bottom_accuracy_gap=y[:,0].mean()-y[:,-1].mean(),
                 top_wrong_pools=int(wrong.sum()),top_wrong_mean_s=g.macro(np.where(wrong,s[:,0],np.nan)),
                 high_s_wrong_top_rate=(wrong&(s[:,0]>=.8)).mean(),
                 tiny_s_top_rate=(s[:,0]<1e-6).mean(),zero_mad_pools=int((mad==0).sum()),
                 flagged_pools=int(flag.sum()),flagged_winner_rate=(flag&(order[:,0]==extreme)).mean(),
                 accuracy_drop_flagged=self.y[rows,np.where(flag,idx,order[:,0])].mean(),
                 score_drop_flagged=self.s[rows,np.where(flag,idx,order[:,0])].mean(),
                 accuracy_drop_farthest=self.y[rows,idx].mean(),score_drop_farthest=self.s[rows,idx].mean())
        return ep,curves,out

def contrasts(reg):
    # The Phase 5 matched control comparisons, plus every available S0 match.
    known=set(reg['feature_columns'])
    pairs=list(dict.fromkeys(pair_specs(reg)))
    for a in reg['feature_columns']:
        if '__' in a:
            b='S0__'+a.split('__',1)[1]
            if a!=b and b in known and (a,b) not in pairs:pairs.append((a,b))
    return pairs

def corrected(df,keys,group,primary=True):
    for key in keys:
        p=key+'_p'
        for method in ('bh','by','holm'):
            df[p+'_'+method]=np.nan
        for _,part in df.groupby(group,sort=False,dropna=False):
            for method in ('bh','by','holm'):
                ix=part.index
                if primary and method=='holm':ix=part.index[part.primary]
                if len(ix):df.loc[ix,p+'_'+method]=adjust(part.loc[ix,p],method)
    return df

def evaluate(g,mm,reg,signs,split,n,production,root):
    b=Budget(g,n)
    if production:b.check(split)
    cols=reg['feature_columns']; prim=set(reg['primary_columns'])
    pairs=contrasts(reg)
    specials=set(a for pair in pair_specs(reg) for a in pair)
    cache={}; ci=Intervals(g); counts={}
    rows={k:[] for k in ['correlations','topk','curves','extremes','effects','paired','seed_results']}
    index={c:i for i,c in enumerate(cols)}
    baseorder=[c for c in cols if c in specials or c.startswith('S0__')]
    base_set=set(baseorder)
    rest=[c for c in cols if c not in base_set]
    all_scores=['all_rho','wrong_only_rho','all_tau_b','wrong_only_tau_b','top1','score1',
                'ndcg4','precision4','score4','survival4','first_correct']
    randoms={'top1':b.rand_y,'score1':b.rand_s,'ndcg4':ratio(b.rand_dcg[:,3],b.idcg[:,3]),
             'survival4':b.rand_surv[:,3],'first_correct':b.rand_first}
    majority=g.baselines(n)['majority'].astype(float)
    paired_index={}
    for a,z in pairs:paired_index.setdefault(a,[]).append(z)
    def compare(a,ep):
        for z in paired_index.get(a,[]):
            other=cache[z]
            for endpoint in all_scores:
                delta=ep[endpoint]-other[endpoint]
                row=dict(split=split,n=n,a=a,b=z,endpoint=endpoint,
                         phase5_pair=(a,z) in original,matched_pools=int(np.isfinite(delta).sum()))
                ci.add(row,'delta',delta)
                rows['paired'].append(row)
    original=set(pair_specs(reg))
    start=time.monotonic()
    for i,c in enumerate(['confidence']+baseorder+rest):
        conf=c=='confidence'; sign=1 if conf else signs[c]
        x=g.conf[:,:n] if conf else mm[index[c]].reshape(-1,g.n)[:,:n]*sign
        base=dict(split=split,n=n,feature=c,primary=c in prim,direction=sign)
        ep=b.corr(x,base,ci,rows['correlations'])
        sel,curve,out=b.ranking(x,base,rows['topk'])
        rows['curves'].append(curve);rows['extremes'].append(out)
        ep.update(sel)
        for seed,mask in b.seed_masks.items():
            rows['seed_results'].append(dict(base,seed=seed,pools=int(mask.sum()),
               **{k:mean(ep[k][mask]) for k in ['top1','score1','ndcg4','survival4','first_correct']}))
        if conf:
            confidence=ep
            continue
        counts[c]=int(ep['top1'].sum())
        for ref,refmap in [('random',randoms),('confidence',confidence),('majority',{'top1':majority})]:
            for k in (all_scores if ref=='confidence' else refmap):
                v=ep[k]-refmap[k]
                row=dict(base,reference=ref,endpoint=k,matched_pools=int(np.isfinite(v).sum()))
                ci.add(row,'delta',v)
                rows['effects'].append(row)
        if c in base_set:cache[c]=ep
        else:compare(c,ep)
        if i%250==0 or i==len(cols):
            print(f'{split} N={n}  {i}/{len(cols)}  {time.monotonic()-start:.0f}s',flush=True)
    for c in baseorder:compare(c,cache[c])
    ci.flush()
    ck(set(counts)==set(cols),'Incomplete registry coverage')
    if production:
        payload=np.array([counts[c] for c in cols],dtype='<i4').tobytes()
        ck(hashlib.sha256(payload).hexdigest()==EXPECTED[split+str(n)]['top1'],
           f'Phase 5 top-one mismatch on {split}, N={n}')
    for name,rec in rows.items():
        t=pd.DataFrame(rec)
        if name=='correlations':
            ck(len(t)==(len(cols)+1)*len(SUBSETS),'Missing correlation rows')
            geo=t[t.feature!='confidence'].copy()
            corrected(geo,['rho','tau_b'],['subset'])
            t=pd.concat([geo,t[t.feature=='confidence']],ignore_index=True)
            for key in ('rho_mean','tau_b_mean'):
                t[key+'_rank']=t[key].where(t.feature!='confidence').groupby(t.subset).rank(method='min',ascending=False)
        if name=='topk':
            ck(len(t)==(len(cols)+1)*len(b.ks),'Incomplete K grid')
            for key in ('precision','mean_score','survival','ndcg'):
                t[key+'_rank']=t[key].where(t.feature!='confidence').groupby(t.k).rank(method='min',ascending=False)
        if name=='effects':corrected(t,['delta'],['reference','endpoint'])
        if name=='paired':
            ck(len(t)==len(pairs)*len(all_scores),'Missing contrast')
            corrected(t,['delta'],['endpoint'],False)
            for _,group in t[t.phase5_pair].groupby('endpoint'):
                t.loc[group.index,'phase5_pair_holm']=adjust(group.delta_p,'holm')
        t.to_parquet(root/f'{name}_{split}_{n}.parquet',index=False,compression='zstd')
    return dict(features=len(counts),primary=len(prim),pools=len(b.y),n=n,
                questions=g.nq,families=g.nc,split=split,paired_comparisons=len(pairs),
                mixed=int(b.target.mixed.sum()),all_wrong=int(b.target.aw.sum()),all_correct=int(b.y.all(1).sum()),
                phase5_top1_matches=len(counts) if production else None,seconds=time.monotonic()-start)

def combine(tmp,root,reg):
    names=['correlations','topk','curves','extremes','effects','paired','seed_results']
    for name in names:
        parts=sorted(tmp.glob(name+'_*.parquet'))
        ck(len(parts)==5,'Incomplete result partitions')
        # Combine one result family at a time to bound memory use.
        data=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True)
        data.to_parquet(root/(name+'.parquet'),index=False,compression='zstd')
        del data
    corr=pd.read_parquet(root/'correlations.parquet')
    tops=pd.read_parquet(root/'topk.parquet')
    cs=corr[corr.feature!='confidence']
    ix=['split','n','feature','primary','direction']
    overview=cs.pivot(index=ix,columns='subset',values=['rho_mean','tau_b_mean','rho_questions','rho_p_by','tau_b_p_by'])
    overview.columns=['_'.join(k) for k in overview.columns]
    overview=overview.reset_index()
    for k,keys in [(1,['precision','mean_score','first_correct_rank']),(4,['precision','survival','conditional_survival','ndcg','mean_score'])]:
        z=tops[tops.k==k][ix+keys].rename(columns={c:c+'_'+str(k) for c in keys})
        overview=overview.merge(z,on=ix,validate='one_to_one')
    overview['representation']=overview.feature.str.split('__',n=1).str[0]
    overview['metric']=overview.feature.str.split('__',n=1).str[-1]
    ck(len(overview)==len(reg['feature_columns'])*5,'Incomplete overview')
    overview.sort_values(['split','n','rho_mean_all'],ascending=[True,True,False]).to_csv(root/'all_signals.csv',index=False)
    table=overview[overview.n==32].pivot(index=['feature','primary','direction','representation','metric'],
            columns='split',values=['rho_mean_all','rho_mean_wrong_only','rho_mean_mixed_wrong_only',
            'rho_mean_all_wrong','tau_b_mean_all','tau_b_mean_wrong_only','precision_1','survival_4',
            'ndcg_4','rho_p_by_all','rho_p_by_wrong_only'])
    table.columns=['_'.join(k) for k in table.columns]
    table=table.reset_index()
    comparable=table[['rho_mean_all_development','rho_mean_all_transfer']].notna().all(axis=1)
    table['rho_sign_agrees_dev_transfer']=(np.sign(table.rho_mean_all_development)==np.sign(table.rho_mean_all_transfer)).where(comparable)
    table.sort_values('rho_mean_all_development',ascending=False).to_csv(root/'cross_split_32.csv',index=False)
    tops[tops.feature=='confidence'].to_csv(root/'baselines.csv',index=False)
    summary=overview.groupby(['split','n','representation']).agg(
        signals=('feature','size'),median_rho=('rho_mean_all','median'),
        median_wrong_rho=('rho_mean_wrong_only','median'),median_top1=('precision_1','median'),
        median_ndcg4=('ndcg_4','median'),median_survival4=('survival_4','median'))
    summary.to_csv(root/'representations.csv')
    plot(root,overview,reg)

def plot(root,overview,reg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    curves=pd.read_parquet(root/'curves.parquet')
    core=[x.split('__',1)[1] for x in reg['primary_columns'] if x.startswith('S0__')]
    with PdfPages(root/'ranking.pdf') as pdf:
        for split in SPLITS:
            a=overview[(overview.split==split)&(overview.n==32)]
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle(f'{split.capitalize()}  /  N = 32  /  {len(a):,} geometric signals',fontsize=16)
            for ax,key,title in zip(axes[0],['rho_mean_all','rho_mean_wrong_only'],['All candidates','Wrong candidates only']):
                z=a.pivot(index='representation',columns='metric',values=key).reindex(index=['S'+str(i) for i in range(7)],columns=core)
                v=np.nan_to_num(z.to_numpy())
                lim=max(.05,np.abs(v).max())
                im=ax.imshow(z,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
                ax.set_xticks(range(len(core)),[k.replace('_',' ') for k in core],rotation=65,ha='right',fontsize=8)
                ax.set_yticks(range(7),z.index); ax.set_title('Spearman  /  '+title)
                fig.colorbar(im,ax=ax,shrink=.7)
            c=curves[(curves.split==split)&(curves.n==32)]
            for ax,k,ref,title in zip(axes[1],['mean_score','accuracy'],['random_score','random_accuracy'],['Mean S','Fraction correct']):
                geom=c[c.feature!='confidence']
                values=np.stack(geom[k])
                low,mid,high=np.percentile(values,[5,50,95],axis=0); rank=np.arange(1,33)
                ax.fill_between(rank,low,high,color='#c1d9ed',label='5th–95th percentiles across signals')
                ax.plot(rank,mid,color='#15436a',label='Median signal')
                ax.plot(rank,c[c.feature=='confidence'][k].iloc[0],color='#ba5427',label='Confidence')
                ax.axhline(c[ref].iloc[0],ls='--',color='#404040',label='Random')
                ax.set(xlabel='Rank (1 = preferred)',ylabel=title,xlim=(1,32))
                ax.legend(fontsize=7,loc='best')
            pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained')
        fig.suptitle('Frozen directions  /  N = 32  /  one point per signal')
        for ax,k,label in zip(axs,['rho_mean_all','rho_mean_wrong_only'],['All candidates','Wrong candidates only']):
            p=overview[overview.n==32].pivot(index=['feature','primary'],columns='split',values=k).reset_index()
            for flag,col,title in [(False,'#86a1b6','Extended'),(True,'#bf4c1c','Primary')]:
                z=p[p.primary==flag];ax.scatter(z.development,z.transfer,s=9,c=col,label=title,alpha=.6)
            ax.axhline(0,lw=.7,color='k');ax.axvline(0,lw=.7,color='k')
            ax.set(xlabel='Development Spearman',ylabel='Transfer Spearman',title=label);ax.legend()
        pdf.savefig(fig);plt.close(fig)

def self_checks():
    from scipy.stats import spearmanr,kendalltau
    rng=np.random.default_rng(32)
    for n in [6,32,64]:
        x=rng.integers(-3,5,(20,n)).astype('f')
        s=rng.integers(0,6,(20,n))/5
        x[0]=1;s[1]=1;s[2]=0;s[3,:-1]=1
        if n==6:
            x[-1]=np.arange(n); s[-1]=[.2,.6,.4,.8,1.,1.]
        y=s==1
        vals=RankTarget(s,y).evaluate(x)
        for w,v in enumerate(vals):
            for i in range(len(s)):
                mask=~y[i] if w else np.ones(n,bool)
                a=x[i,mask]; z=s[i,mask]
                if len(z)<2 or np.ptp(z)==0 or np.ptp(a)==0:
                    ck(np.isnan(v[:,i]).all(),'Undefined correlation')
                else:
                    np.testing.assert_allclose(v[:,i],[spearmanr(a,z)[0],kendalltau(a,z)[0]],atol=1e-12)
    df=pd.DataFrame(dict(question_id=['A']*4+['B']*4,seed=0,attempt=list(range(4))*2,
        family_id=['A']*4+['B']*4,canonical='0',invalid=False,confidence=1.,
        correct=[0,1,1,0]+[0]*4,score=[.1,1.,1.,.2]+[0.]*4))
    g=Groups(df,4,0); b=Budget(g,4); t=[]
    ep,c,_=b.ranking(np.ones((2,4)),{},t)
    ck(t[1]['precision']==.25 and t[1]['conditional_survival']==1 and t[1]['survival']==.5
       and t[1]['zero_idcg']==1 and t[1]['first_correct_rank']==2 and t[0]['precision']==0,'Top K tests')
    np.testing.assert_allclose(t[1]['ndcg'],(.1+b.discount[1])/(1+b.discount[1]))
    np.testing.assert_allclose(t[1]['random_survival'],5/12)
    ck(np.isnan(ep['first_correct'][1]),'Undefined first correct')
    print('Passed rank, tie, subset, random, zero-gain and oracle checks.',flush=True)

GUIDE="""ATML • Phase 7 • Reading the results

Start with cross_split_32.csv. Each row is a geometric signal. The order uses
development Spearman, with every row retained. all_signals.csv covers all five
split and pool-size combinations. representations.csv gives descriptive medians
over metrics, which can differ in composition. Use paired.parquet for matched
comparisons. ranking.pdf shows the 119 primary cells and all-signal distributions.
The shaded rank profiles are feature percentiles, not confidence intervals.

Protocol
The main budget uses attempts 0–31 on each question and seed. Development and
transfer also use 0–63. K = 1, 2, 4, 8, 16, 24 and 32. K = 64 is an additional
full-pool check when available. Positive direction means higher is preferred.
All geometric signs come from Phase 5 development AUROC at 32. Confidence uses
higher values with nonfinite entries tied last and counted in the report. Ties in selection preserve earliest attempt. No retuning, voting
model, or learned features. Training is descriptive. Transfer is a check of
frozen rules. The final test stays sealed. S measures reference support.

7.1–7.5  correlations.parquet
Within each question and seed, use midrank Spearman and Kendall tau-b. The
five subsets are all candidates, wrong candidates over pools with errors,
all-wrong pools, mixed pools with both classes, and just errors in mixed pools.
Rank again within each subset. Fewer than two values or either constant input
gives undefined. All-correct pools have constant S. Missing estimates remain
blank. Eligibility counts include two-item pools. Raw values undo the frozen
sign. The pooled Spearman column is a secondary candidate-level diagnostic.
Average eligible seeds per question, then average questions equally.

7.6–7.12  curves.parquet, topk.parquet, seed_results.parquet, baselines.csv
Arrays in curves start at rank 1. Each topk row reports linear-gain S NDCG
with discount 1/log2(rank+1), excluding zero ideal gain. Precision counts
binary successes divided by K. Survival is any correct in K. Conditional
survival and mean first-correct rank exclude pools without a correct attempt.
Lower first rank is better. Random metrics are exact expectations for uniform
permutations without replacement. The expected first hit is (N+1)/(hits+1)
when hits>0. Full-pool survival equals oracle availability. Seed summaries
include selection and ranking endpoints. baselines.csv contains confidence
rankings alongside the random expectations.

7.13  extremes.parquet
Top-to-bottom gaps, tied winners, wrong winners with S >= .8 and winners with
S < 1e-6. Rates use all pools unless named conditional. Report sensitivity
after dropping one value farthest from each pool median (earliest tie) and
after doing so only if deviation > 3.5 times 1.4826 MAD with MAD > 0.
These diagnostics never change the main ranking or use targets for sorting.

7.14  paired.parquet and effects.parquet
Each delta is A minus B or feature minus reference, paired on common eligible
pools before averaging seeds. The 221 original pairs include PCA, three random
bases and complement controls. All other available matching S0 comparisons
are included. Effects include confidence, random selection and top-one
versus majority. The majority rule ignores invalid votes, breaks ties at the
earliest winning attempt, and uses attempt zero if all are invalid.
K=4 is a fixed diagnostic for paired short-list retention. All K are descriptive
in topk. Negative first-correct deltas favor the first method.

Uncertainty
Each reported interval uses a paired percentile bootstrap of whole families
with replacement, keeping questions and seeds together. The estimates are
conditional on the fixed calibration. Two-sided p-values use a family-cluster
t approximation against zero. An undefined standard error can leave p blank.
Holm covers primary geometric signals. BH and BY cover all geometric signals.
For paired comparisons Holm/BH/BY cover all pairs. phase5_pair_holm covers
only the pre-existing pair family. Corrections are separate per split, budget,
endpoint, subset and reference as applicable. Intervals are pointwise. These
tests do not adjust for searching across different endpoints. Development
results are descriptive because directions were fitted there. Inspect effect
size, transfer, baselines and eligibility before interpreting a small p-value.

Read a table with pandas.read_parquet('correlations.parquet').
The exact registry, directions and software provenance accompany the outputs.
"""

def execute(phase4=None,mode='production',bootstrap=2000,output=None):
    start=time.monotonic()
    ck(mode in ('production','pilot') and isinstance(bootstrap,int) and bootstrap>0,'Bad mode or bootstrap')
    pilot=mode=='pilot'; boot=100 if pilot else bootstrap
    self_checks()
    p,r,reg,by,ext=inputs(phase4); signs,raw=frozen(reg)
    dest=Path(output or ('/kaggle/working' if Path('/kaggle/working').is_dir() else '.')).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    name='phase_07_'+mode
    root=dest/name; review=dest/(name+'_review.zip')
    runs=[];seen=set()
    with tempfile.TemporaryDirectory(prefix='phase7_',dir=dest) as tmp, threadpool_limits(limits=2):
        work=Path(tmp); stage=work/name; stage.mkdir()
        for split in SPLITS:
            print('Verifying and loading',split,flush=True)
            mm,df,path=read_split(by[split],split,reg,ext,work,pilot)
            n=32 if split=='train' else 64
            g=Groups(df,n,boot)
            missing=~np.isfinite(g.conf)
            if missing.any():
                ck(not missing.all(),'No usable confidence baseline')
                # Same preference as Phase 5. Use a finite value to keep pair signs defined.
                floor=np.nextafter(g.conf[~missing].min(),-np.inf)
                ck(np.isfinite(floor),'No finite confidence floor')
                g.conf[missing]=floor
                print('Confidence values placed last:',int(missing.sum()),flush=True)
            s=df.score.to_numpy(float)
            ck(np.isfinite(s).all() and np.all((s>=0)&(s<=1)) and np.array_equal(s==1,g.y.ravel()),
               'Score bounds or label mismatch')
            ck(not seen.intersection(g.qids),'Question overlap'); seen.update(g.qids)
            seeds={0} if split=='train' else {0,1,2}
            ck(set(g.seeds)==seeds and np.all(np.bincount(g.qi)==len(seeds)),'Incomplete seed coverage')
            if not pilot:
                ck((g.nq,g.nc)=={'train':(5000,4999),'development':(300,300),'transfer':(200,200)}[split],
                   'Question/family coverage')
            for budget in sorted({32,n}):
                run=evaluate(g,mm,reg,signs,split,budget,not pilot,work)
                run['nonfinite_confidence_ranked_last']=int(missing[:,:budget].sum())
                runs.append(run)
            del mm,g,df; gc.collect(); path.unlink()
        combine(work,stage,reg)
        (stage/'frozen_directions.json').write_bytes(raw)
        shutil.copyfile(p.parent/'feature_registry.json',stage/'feature_registry.json')
        (stage/'README.txt').write_text(GUIDE,encoding='utf8')
        report=dict(status='PILOT_ONLY' if pilot else 'COMPLETE',mode=mode,test_opened=False,
            phase4_sha256=digest(p),registry_sha256=REG_SHA,directions_sha256=FROZEN_SHA,
            script_sha256=digest(__file__),bootstrap=boot,bootstrap_seed=4310,main_n=32,
            features=len(signs),primary=len(reg['primary_columns']),runs=runs,review=str(review),
            seconds=time.monotonic()-start,output_sha256={f.name:digest(f) for f in stage.iterdir()})
        save(stage/'run_report.json',report)
        path=work/review.name
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in sorted(stage.iterdir()):z.write(f,f.name)
        with zipfile.ZipFile(path) as z:ck(z.testzip() is None,'Review ZIP integrity')
        root.mkdir(exist_ok=True)
        for f in stage.iterdir():os.replace(f,root/f.name)
        os.replace(path,review)
    print(report['status'],len(signs),'signals;',round(report['seconds'],1),'seconds',flush=True)
    print('Review ZIP',review,flush=True)
    return report

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--phase4',help='Path to the original phase_04_report.json')
    cli.add_argument('--mode',choices=['pilot','production'],default='production')
    cli.add_argument('--bootstrap',type=int,default=2000)
    cli.add_argument('--output',help='Parent folder for outputs')
    cli.add_argument('--self-test',action='store_true')
    args=cli.parse_args()
    if args.self_test:self_checks()
    else:execute(args.phase4,args.mode,args.bootstrap,args.output)
