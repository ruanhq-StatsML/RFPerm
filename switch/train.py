"""Pre-specified forks of a shared SFT trajectory. No human label in either RL objective."""
from features import *
from copy import deepcopy
import math,statistics
from torch.nn import functional as F

SEEDS=[2451,2452,2453]
ar=t.arange(n)
targets=gid[resp]
def new_adapter():
    h=t.nn.Linear(128,K+1)
    t.nn.init.zeros_(h.weight); t.nn.init.zeros_(h.bias)
    return h
def tilt(net,h):
    return net(F.layer_norm(h,(128,)))
def conditional(net,h,m,g,l):
    # Each of the 512 most frequent tokens gets an individual shift.
    # The other tokens share one shift and keep their exact relative probabilities.
    q=tilt(net,h)
    return l+q.gather(-1,g.unsqueeze(-1)).squeeze(-1)-(m+q).logsumexp(-1)
def prefer(ind):
    return ind,label[ind]
def nll(net,ind):
    ix=prefer(ind)
    return -conditional(net,hidden[ix],mass[ix],targets[ix],logs[ix]).mean(1)
def logprob(net,ind):
    return conditional(net,hidden[ind],mass[ind],targets[ind],logs[ind]).mean(2)
@t.no_grad()
def smoke(net):
    ids=t.cat((post[:2],resp[:2,0]),1)
    states=LM.gpt_neox(ids,use_cache=False).last_hidden_state[:,P-1:-1]
    full=LM.embed_out(states)[:,:,:V]+tilt(net,states).index_select(2,gid)
    ll=full.log_softmax(-1).gather(2,resp[:2,0,:,None]).squeeze(-1).mean(1)
    diff=(ll-logprob(net,ar[:2])[:,0]).abs().max().item()
    assert diff<.0002,diff
    return diff
gen=new_adapter()
rank=model()
# Roll out two independent 16-token continuations per context. No decoding shortcut.
@t.no_grad()
def rollout(net,ind):
    p=post[ind].repeat_interleave(2,0)
    inp=p; kv=None; hs=[];ms=[];acts=[]
    for i in range(T):
        r=LM.gpt_neox(inp,past_key_values=kv,use_cache=True)
        kv=r.past_key_values
        h=r.last_hidden_state[:,-1];z=LM.embed_out(h)[:,:V]
        logits=z+tilt(net,h).index_select(1,gid)
        inp=t.multinomial(logits.softmax(-1),1)
        top=z.index_select(1,head)
        z.index_fill_(1,head,float('-inf'))
        ms.append(t.cat([top,z.logsumexp(1,keepdim=True)],1).log_softmax(1))
        acts.append(inp);hs.append(h)
    a=t.cat(acts,1)
    enc=LM.gpt_neox(t.cat([p,a],1),use_cache=False).last_hidden_state[:,P:]
    val=score(rm,standard(features(p,a,enc))).view(-1,2)
    return t.stack(hs,1),t.stack(ms,1),gid[a],val,a

roll=[];timings=[]
def update(net,kind,arm,ind,checkpoint,seed):
    # Every fork resets its optimizer. Same 16 minibatches of 8 prompts.
    tic=time.monotonic()
    task=kind=='generation'
    rate=.0015 if task else .002
    opt=t.optim.AdamW(net.parameters(),lr=rate,weight_decay=.01)
    prior=deepcopy(net).requires_grad_(False)
    t.manual_seed(seed+checkpoint*101)
    for step,ii in enumerate(ind.split(8)):
        opt.zero_grad()
        if arm in ('sft','warm'):
            loss=nll(net,ii).mean() if task else ce(score(net,X[ii]),label[ii])
        elif not task:
            # Enumerate both legal actions in this distinct, finite-choice task.
            logpi=score(net,X[ii]).log_softmax(1)
            init=score(prior,X[ii]).log_softmax(1)
            loss=(logpi.exp()*(.10*(logpi-init)-reward[ii])).sum(1).mean()
        else:
            h,base,act,val,a=rollout(net,ii)
            adv=(val-val.flip(1)).flatten()
            q=tilt(net,h); lq=(base+q).log_softmax(-1)
            lp=(base+tilt(prior,h)).log_softmax(-1)
            kl=(lq.exp()*(lq-lp)).sum(-1).mean()
            relative=q.gather(2,act[:,:,None]).squeeze(-1)-(base+q).logsumexp(-1)
            loss=-(relative.mean(1)*adv).mean()+.10*kl
            roll.append(dict(checkpoint=checkpoint,seed=seed,step=step,draws=len(a),tokens=a.numel(),
                        proxy=float(val.mean()),kl=float(kl.detach()),eos=int((a==TK.eos_token_id).sum()),
                        unique=int(t.unique(a,dim=0).shape[0])))
        assert t.isfinite(loss)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    timings.append(dict(task=kind,arm=arm,checkpoint=checkpoint,seed=seed,n=len(ind),
                         seconds=round(time.monotonic()-tic,4)))
    return net

snapshots={}
mon=[]
stream=ar[rng['stream']];ref=ar[rng['ref']]
for ck in range(M,CK[-1]+1,M):
    for task,net in [('generation',gen),('choice',rank)]:
        update(net,task,'warm',stream[ck-M:ck],ck,SEED)
        if ck not in CK:continue
        block=stream[ck:ck+M]
        start=deepcopy(net)
        for role,ids in [('reference',ref),('incoming',block)]:
            with t.no_grad():
                v=nll(start,ids) if task=='generation' else F.cross_entropy(score(start,X[ids]),label[ids],reduction='none')
                mon.extend(dict(task=task,checkpoint=ck,role=role,loss=float(z)) for z in v)
        s=update(deepcopy(start),task,'sft',block,ck,SEED)
        assert any(not t.equal(u,v) for u,v in zip(s.parameters(),start.parameters()))
        # In the finite task RL expectation is exact and has no sampling randomness.
        rl=[update(deepcopy(start),task,'rl',block,ck,seed) for seed in (SEEDS if task=='generation' else [SEED])]
        for z in rl:assert any(not t.equal(u,v) for u,v in zip(z.parameters(),start.parameters()))
        snapshots[(task,ck)]={'freeze':[start],'sft':[s],'rl':rl}
        say('FORK',task,ck,'ok',smoke(s) if task=='generation' else '')
write('monitor',mon);write('timing',timings);write('rollouts',roll)
assert sum(i['tokens'] for i in roll)==len(CK)*len(SEEDS)*M*2*T

def ratio(x):return round(float(t.as_tensor(x).double().mean()),8)
def se(d):return float(d.double().std()/math.sqrt(len(d)))
crit=statistics.NormalDist().inv_cdf(1-.05/16)
@t.no_grad()
def evaluate(split):
    ind=ar[rng[split]]
    tab=[]; ledger=[]
    for (task,ck),arms in snapshots.items():
        hits={};losses={};allrl=[]
        for arm,nets in arms.items():
            b=[];ls=[]
            for net in nets:
                zz=t.cat([logprob(net,j) if task=='generation' else score(net,X[j]) for j in ind.split(96)])
                yes=zz.gather(1,label[ind,None]).squeeze(-1)
                no=zz.gather(1,1-label[ind,None]).squeeze(-1)
                b.append((yes>no).float()+.5*(yes==no).float())
                ls.append(-yes if task=='generation' else F.cross_entropy(zz,label[ind],reduction='none'))
            hits[arm]=t.stack(b).double().mean(0)
            losses[arm]=t.stack(ls).double().mean(0)
            if arm=='rl':allrl=b
        d=hits['rl']-hits['sft'];u=hits['rl']-hits['freeze']
        z=crit if split=='dev' else 1.959964
        lb=ratio(d)-z*se(d);lf=ratio(u)-z*se(u)
        rmhit=(reward[ind].argmax(1)==label[ind]).float()
        out=dict(split=split,task=task,checkpoint=ck,n=len(d),freeze=ratio(hits['freeze']),
                 sft=ratio(hits['sft']),rl=ratio(hits['rl']),direct_reward=ratio(rmhit),
                 delta=ratio(d),lower=lb,upper=ratio(d)+z*se(d),vs_freeze=ratio(u),low_freeze=lf,
                 plus=int((d>1e-9).sum()),minus=int((d< -1e-9).sum()),equal=int((abs(d)<=1e-9).sum()),
                 sft_loss=ratio(losses['sft']),rl_loss=ratio(losses['rl']),
                 min_seed=min(ratio(b) for b in allrl),max_seed=max(ratio(b) for b in allrl))
        if split=='dev':
            out['eligible']=int(lb>.01 and lf>0 and (task!='generation' or out['rl_loss']-out['sft_loss']<=.05))
        tab.append(out);say('SCORE',split,task,ck,out['sft'],out['rl'],out['delta'],out['lower'])
        for i in range(len(d)):
            ledger.append(dict(task=task,checkpoint=ck,index=i,freeze=float(hits['freeze'][i]),
                 sft=float(hits['sft'][i]),rl=float(hits['rl'][i]),rm=float(rmhit[i]),
                 d_nll=float(losses['rl'][i]-losses['sft'][i])))
    write(split,tab);write(split+'_pairs',ledger)
    return tab
dev=evaluate('dev')
lock={}
for task in ['generation','choice']:
    feasible=[r['checkpoint'] for r in dev if r['task']==task and r['eligible']]
    lock[task]=min(feasible) if feasible else None
dump('decision',dict(first_eligible=lock,crit=crit,margin=.01,planned_tests=16,generation_nll_tolerance=.05,
      seeds=SEEDS,model='EleutherAI/pythia-14m',revision='cf967c0a9a04383db6f7b1108d86b2962634b4ac'))
token=hashlib.sha256(Path('out/decision.json').read_bytes()).hexdigest()
say('DECISION LOCKED',lock,token)
test=evaluate('test')
assert token==hashlib.sha256(Path('out/decision.json').read_bytes()).hexdigest()
say('EVALUATION COMPLETE')
