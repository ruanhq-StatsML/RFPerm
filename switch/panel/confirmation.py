"""New prompts, existing communities, locked after the descriptive first split.

Primary confirmatory question: choice at k=2M, mean across the original
communities with >=128 unused eligible pairs, up to 1024 more per community.
Require lower one-sided normal bound >1 pp vs SFT, >0 vs frozen and >0
vs direct reward for recommending the update (intersection test, z=1.645).
All other checkpoints and first-action policies are sensitivity analyses.
No score from the new holdout is allowed into an action. Refit and require
that all original paired hits, validation decisions and RFPerm tests agree.
"""
from study import *
from collections import defaultdict
def rows(d,k):return list(csv.DictReader((Path(d)/(k+'.csv')).open()))
source=Path('panel/report')
def extend(s,n):
    # Preserve exactly the same hash order, prompt and response guards.
    import inspect
    work=inspect.getsource(prepare)
    assert work.count('len(data)==2048')==2
    work=work.replace('len(data)==2048','len(data)=='+str(n+1024))
    ns=dict(globals())
    exec(work,ns)
    a=ns['prepare'](s)
    assert len(a)>=n
    assert len({tuple(u[0]) for u in a})==len(a)
    assert len({tuple(sorted(map(tuple,u[1]))) for u in a})==len(a)
    return a

def do_one(s,old,ledger):
    st=time.monotonic()
    name=s['key'];n=int(s['total']);m=int(s['step'])
    data=extend(dict(s),n)
    tail=len(data)-n
    if tail<128:
        send(ROOT,'coverage',dict(key=name,extra=tail,status='under128'))
        return
    d=BASE/'check'
    d.mkdir(exist_ok=True)
    if not (d/'input').exists():(d/'input').symlink_to(BASE/'input',target_is_directory=True)
    out=d/'out'
    if out.exists():shutil.rmtree(out)
    out.mkdir()
    (d/'data.json').write_text(json.dumps(data))
    f=(BASE/'features.py').read_text()
    f=f[:f.index('M=128')]+f"""M={m}
CK=[M,M*2,M*4,M*8]
ROLES={{'rm':2*M,'ref':M,'stream':9*M,'dev':3*M//2,'test':5*M//2,'again':{tail}}}
assert LM.num_parameters()==14067712
tag=TK.encode('\\nAnswer:',add_special_tokens=False)
post,resp,label=tuple(t.tensor(x) for x in zip(*json.loads(Path('data.json').read_text())))
"""+f[f.index('rng={};k=0'):]
    # Only choice is in scope. Preserve the original microbatch boundaries.
    f=f[:f.index('    hidden=t.empty')]+f"""    feats=t.empty(n,2,131)
    for start,end in [(0,{n}),({n},n)]:
        for j in range(start,end,12):
            b=slice(j,min(j+12,end));p=post[b].repeat_interleave(2,0);a=resp[b].flatten(0,1)
            h=LM.gpt_neox(t.cat([p,a],1),use_cache=False).last_hidden_state
            feats[b]=features(p,a,h[:,P:]).view(-1,2,131)
    return feats
feat=precompute()
"""+f[f.index("mu=feat"):]
    (d/'features.py').write_text(f)
    t=(BASE/'train.py').read_text()
    t=patch(t,"[('generation',gen),('choice',rank)]","[('choice',rank)]")
    t=patch(t,"assert sum(i['tokens'] for i in roll)==len(CK)*len(SEEDS)*M*2*T","assert not roll")
    t=patch(t,";write('rollouts',roll)","")
    # First two evaluations are identity checks. The new partition is last.
    (d/'train.py').write_text(t+"\nevaluate('again')\n")
    mon=patch((BASE/'monitor.R').read_text(),'length(a)==512,length(b)==128',f'length(a)=={m},length(b)=={m}')
    mon=patch(mon,'nrow(a)==8','nrow(a)==4')
    mon=patch(mon,'for(i in 1:8)','for(i in 1:4)')
    (d/'monitor.R').write_text(mon)
    try:
        for cmd in [[sys.executable,'-B','train.py'],['Rscript','monitor.R']]:
            done=subprocess.run(cmd,cwd=d,capture_output=True,timeout=300)
            if done.returncode:
                if cmd[0]=='Rscript':print(done.stderr.decode('utf-8','replace')[-450:])
                print('TRACE',name,cmd[-1],re.findall(r'line \d+|[A-Za-z]+Error',done.stderr.decode('utf-8','replace'))[-6:])
                raise RuntimeError('fit')
    finally:(d/'data.json').unlink(missing_ok=True)
    diff=0;trip={};mismatches=collections.Counter()
    for j in ['test','dev']:
        for r in rows(out,j+'_pairs'):
            z=ledger[name,j,r['checkpoint'],r['index']]
            for col,v in zip(('freeze','sft','rl','rm'),z):
                mismatches[col]+=int(abs(float(r[col])-float(v))>1e-7)
    diff=sum(mismatches.values())
    for a,b in [('rfperm','p'),('dev','eligible')]:
        for r in rows(out,a):
            prev=old[name,r['checkpoint']]
            gap=abs(float(prev[b])-float(r[b]))
            trip[b]=max(gap,trip.get(b,0))
            diff+=int(gap>1e-8)
    # Preserve the strict primary criterion. Export nonidentical refits separately
    # for sensitivity, never reclassify them as verified.
    status='refit' if diff else 'verified'
    trace=dict(key=name,**mismatches,max_abs_p_diff=trip['p'],gate_diff=trip['eligible'],status=status)
    send(ROOT,'identity',trace)
    if diff: print('REFIT',trace,flush=True)
    with gzip.open(ROOT/'confirmation.csv.gz','at',newline='') as sink:
        w=csv.writer(sink)
        for r in rows(out,'again_pairs'):
            w.writerow([name,r['checkpoint'],r['index'],r['freeze'],r['sft'],r['rl'],r['rm']])
    for r in rows(out,'again'):
        z=old[name,r['checkpoint']]
        send(ROOT,'new',dict(key=name,replication=status,step=m,position=int(r['checkpoint'])//m,**r,
            initial=z['delta'],**{k:z[k] for k in ('p','alert','eligible','loss','perm','point')}))
    send(ROOT,'coverage',dict(key=name,extra=tail,status=status))
    print(status,name,tail,round(time.monotonic()-st,2),flush=True)

def main():
    sources=rows(source,'sources109')
    old={(r['key'],r['checkpoint']):r for r in rows(source,'decisions') if r['task']=='choice'}
    assert len(sources)==109 and len(old)==436
    ledger={}
    for j in range(2):
        with gzip.open(f'panel/sites/RFPerm-sites-{j}/paired.csv.gz','rt') as fp:
            for key,role,task,k,i,*a in csv.reader(fp):
                if task=='choice':ledger[key,role,k,i]=a[:4]
    work=sources[int(sys.argv[1])::2]
    past={r['key'] for r in rows(ROOT,'coverage')} if (ROOT/'coverage.csv').is_file() else set()
    for s in work[:int(sys.argv[2])]:
        if s['key'] in past:continue
        try:do_one(s,old,ledger)
        except Exception as e:
            print('ERROR',s['key'],type(e).__name__,e.__traceback__.tb_next.tb_lineno if e.__traceback__.tb_next else 0)
            if len(rows(ROOT,'coverage') if (ROOT/'coverage.csv').exists() else [])<2:raise
            send(ROOT,'coverage',dict(key=s['key'],extra=0,status=type(e).__name__))
    print('TALLY',collections.Counter(r['status'] for r in rows(ROOT,'coverage')))
    assert len(rows(ROOT,'coverage'))==min(len(work),int(sys.argv[2]))
    assert len(rows(ROOT,'new'))==4*sum(r['status'] in ('verified','refit') for r in rows(ROOT,'coverage'))
if __name__=='__main__':main()
