"""Public TL;DR comparisons. No raw posts, summaries, worker IDs or generated text leave the runner."""
import os, time, hashlib, random, csv, json, re, unicodedata, collections
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED=2451
random.seed(SEED); np.random.seed(SEED); t.manual_seed(SEED)
t.set_num_threads(3); t.set_num_interop_threads(1)
t.use_deterministic_algorithms(True)
START=time.monotonic()
def say(*a):print(round(time.monotonic()-START,2),*a,flush=True)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s or '').split())
def dump(name,data):Path('out/'+name+'.json').write_text(json.dumps(data,indent=2)+'\n')
def write(name,rows):
    with open('out/'+name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
LM=AutoModelForCausalLM.from_pretrained('input/lm',local_files_only=True,use_safetensors=True).eval().requires_grad_(False)
TK=AutoTokenizer.from_pretrained('input/lm',local_files_only=True)
V=len(TK)
T=16
P=64
K=512
M=128
CK=[128,256,512,1024]
ROLES={'rm':4096,'ref':512,'stream':CK[-1]+M,'dev':1200,'test':2400}
assert LM.num_parameters()==14067712 and LM.config.hidden_size==128 and V<=LM.config.vocab_size
tag=TK.encode('\nTL;DR:',add_special_tokens=False)
def select():
    sources=collections.defaultdict(dict); flow=collections.Counter()
    for file in ['train','validation']:
        tab=pq.read_table('input/'+file+'.parquet',columns=['split','info','summaries','choice'])
        flow[file+'_rows']=len(tab)
        for bb in tab.to_batches(max_chunksize=2048):
            for r in bb.to_pylist():
                sp=r['split']; meta=r['info']; post=norm(meta.get('post'))
                ident=meta['id']; z=[norm(q['text']) for q in r['summaries']]
                if not post or not ident or len(z)!=2 or not all(z) or z[0]==z[1] or r['choice'] not in [0,1]:continue
                # Retain one comparison by file order, without looking at its winner.
                if ident not in sources[sp]:sources[sp][ident]=(post,z,r['choice'])
    seenid=set();seentxt=set();seenpair=set()
    data=[]
    for sp,roles in [('train',['rm','ref','stream']),('valid1',['dev']),('valid2',['test'])]:
        pool=sources[sp];flow[sp+'_groups']=len(pool)
        target=sum(ROLES[k] for k in roles)
        keep=[]
        order=sorted(pool,key=lambda k:sha(str(SEED)+'|'+k))
        for a in range(0,len(order),256):
            ids=order[a:a+256]
            strings=[x for ident in ids for x in (pool[ident][0],*[' '+s for s in pool[ident][1]])]
            codes=TK(strings,add_special_tokens=False,verbose=False)['input_ids']
            for i,ident in enumerate(ids):
                post,z,y=pool[ident]; phash=sha(post.casefold())
                p,u,v=codes[i*3:i*3+3]
                if len(p)<P-len(tag) or min(len(u),len(v))<T or u[:T]==v[:T]:
                    flow[sp+'_skip_length_or_tie']+=1;continue
                pp=tuple(p[:30]+p[-(P-len(tag)-30):]+tag)
                pair=tuple(sorted([tuple(u[:T]),tuple(v[:T])]))
                if ident in seenid or phash in seentxt or pair in seenpair or pp in seentxt:
                    flow[sp+'_skip_overlap']+=1;continue
                seenid.add(ident);seentxt.update((phash,pp));seenpair.add(pair)
                keep.append((pp,[u[:T],v[:T]],y))
                if len(keep)>=target:break
            if len(keep)>=target:break
        if sp!='train':ROLES[roles[0]]=len(keep)
        assert len(keep)>=sum(ROLES[k] for k in roles) and len(keep)>450,(sp,len(keep))
        flow[sp+'_kept']=len(keep);data.extend(keep)
    say('FLOW',dict(flow),ROLES)
    dump('flow',dict(counts=dict(flow),roles=ROLES,seed=SEED,checkpoints=CK,block=M,prompt_tokens=P,response_tokens=T))
    return tuple(t.tensor(x) for x in zip(*data))
post,resp,label=select()
rng={};k=0
for role,n in ROLES.items():rng[role]=slice(k,k+n);k+=n
assert k==len(label)
n=k
# A fixed partition of the vocabulary, fitted only on the reward-model block.
freq=t.bincount(resp[rng['rm']].flatten(),minlength=V)
head=t.argsort(freq,descending=True,stable=True)[:K]
gid=t.full((V,),K);gid[head]=t.arange(K)
def features(p,a,h):
    # Conditional hidden states plus content overlap and repetition. No label/annotator metadata.
    overlap=(a[:,:,None]==p[:,None,:-len(tag)]).any(2).float().mean(1)
    dup=(a[:,:,None]==a[:,None,:]).sum(2).gt(1).float().mean(1)
    common=(gid[a]<K).float().mean(1)
    return t.cat([h.mean(1),t.stack([overlap,dup,common],1)],1)
@t.no_grad()
def precompute():
    hidden=t.empty(n,2,T,128)
    masses=t.empty(n,2,T,K+1)
    logs=t.empty(n,2,T)
    feats=t.empty(n,2,131)
    for j in range(0,n,12):
        b=slice(j,j+12); p=post[b].repeat_interleave(2,0); a=resp[b].flatten(0,1)
        h=LM.gpt_neox(t.cat([p,a],1),use_cache=False).last_hidden_state
        acts=h[:,P-1:-1]
        z=LM.embed_out(acts)[:,:,:V]
        lp=z.gather(2,a[:,:,None]).squeeze(-1)-z.logsumexp(-1)
        top=z.index_select(2,head)
        z.index_fill_(2,head,float('-inf'))
        mass=t.cat([top,z.logsumexp(2,keepdim=True)],2).log_softmax(2)
        hidden[b]=acts.view(-1,2,T,128);masses[b]=mass.view(-1,2,T,K+1)
        logs[b]=lp.view(-1,2,T);feats[b]=features(p,a,h[:,P:]).view(-1,2,131)
        if j%1200==0:say('ENCODE',j,n)
    return hidden,masses,logs,feats
hidden,mass,logs,feat=precompute()
assert t.isfinite(mass).all() and t.isfinite(logs).all()
say('CACHE READY',feat.shape)
mu=feat[rng['rm']].mean((0,1));sd=feat[rng['rm']].std((0,1)).clamp_min(.0001)
def standard(x):return ((x-mu)/sd).clamp(-6,6)
X=standard(feat)
# Bradley-Terry reward, linear shared scalar scorer, AdamW with a fixed L2 penalty.
def model(): 
    z=t.nn.Linear(131,1,bias=False); t.nn.init.zeros_(z.weight);return z
rm=model()
def score(net,x):return net(x).squeeze(-1)
def ce(z,y):return t.nn.functional.cross_entropy(z,y)
opt=t.optim.Adam(rm.parameters(),lr=.01)
for _ in range(100):
    opt.zero_grad()
    loss=ce(score(rm,X[rng['rm']]),label[rng['rm']])+.15*rm.weight.square().sum()
    loss.backward();opt.step()
rm.eval().requires_grad_(False)
reward=score(rm,X)
say('REWARD FIT COMPLETE')
