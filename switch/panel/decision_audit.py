"""Reconstruct the decision evidence from paired hits. Standard library only.
Run in switch/panel after transfer.R and validate.py. No forecast is refitted.
"""
import csv,hashlib,statistics as st,gzip,math,collections
from pathlib import Path
D=Path('report')
def csvrows(d,p):
    with (d/(p+'.csv')).open() as f:return list(csv.DictReader(f))
def write(name,a):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]))
        w.writeheader();w.writerows(a)
def avg(ds):
    x=st.mean(ds);se=st.stdev(ds)/math.sqrt(len(ds))
    return dict(mean_pp=x,one_sided_lb=x-1.645*se,lo95=x-1.96*se,hi95=x+1.96*se)
def audited(p):
    for line in (p/'SHA256SUMS').read_text().splitlines():
        code,name=line.split(None,1)
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==code
def delta(r,b):
    return 100*(float(r['rl'])-float(r[b]))
def count(d,t=1e-7):
    return dict(wins=sum(x>t for x in d),ties=sum(abs(x)<=t for x in d),losses=sum(x< -t for x in d))
coverage=[];new=[];identity=[];ledger=collections.defaultdict(dict);timings=[]
for j in range(2):
    p=Path('confirmation/RFPerm-confirmation-'+str(j));audited(p)
    identity+=csvrows(p,'identity')
    coverage+=csvrows(p,'coverage');new+=csvrows(p,'new')
    with gzip.open(p/'confirmation.csv.gz','rt') as f:
        for name,k,i,*v in csv.reader(f):
            assert i not in ledger[name,k]
            ledger[name,k][i]=dict(zip(['freeze','sft','rl','direct_reward'],map(float,v)))
    timings+=csvrows(Path('sites/RFPerm-sites-'+str(j)),'timing')
assert len(coverage)==len(set(r['key'] for r in coverage))==109
ok={r['key'] for r in coverage if r['status'] in ('verified','refit')}
strict={z['key'] for z in identity if z['status']=='verified'}
assert len(identity)==len(ok) and strict=={r['key'] for r in coverage if r['status']=='verified'}
assert strict=={r['key'] for r in new if r['replication']=='verified'}
write('identity',sorted(identity,key=lambda z:z['key']))
assert len(new)==4*len(ok) and set(z['key'] for z in new)==ok
dec=csvrows(D,'decisions');assert len(dec)==872
dmap={(r['key'],r['checkpoint']):r for r in dec if r['task']=='choice'}
comparators=('sft','freeze','direct_reward')
for r in new:
    key=r['key'],r['checkpoint']
    paired=ledger[key]
    assert set(map(int,paired))==set(range(int(r['n'])))
    for col in ('rl',*comparators):
        assert abs(st.mean(v[col] for v in paired.values())-float(r[col]))<1e-7
    for col in ('loss','perm','point','alert','eligible','p'):
        assert float(dmap[key][col])==float(r[col])
    assert abs(float(dmap[key]['delta'])-float(r['initial']))<1e-7
    assert int(r['position'])*int(r['step'])==int(r['checkpoint'])
assert len(ledger)==len(new)
def order(r):return r['key'],int(r.get('position',0))
write('coverage',sorted(coverage,key=order))
write('confirmation',sorted(new,key=order))
audit=[]
for step in (0,128,64,32,-1,-2):
    # Step 0 pools only strict replications. -1 pools all refits and
    # exact replications. -2 retains every match on the underlying hits.
    ident={z['key'] for z in identity if all(float(z[k])==0 for k in ['rl','rm','sft','freeze','gate_diff'])}
    for pos in (2,1,4,8):
        cohort=[z for z in new if int(z['position'])==pos and (step==-1 or (step==-2 and z['key'] in ident) or (step in (0,int(z['step'])) and z['key'] in strict))]
        if len(cohort)<2:continue
        for ctrl in comparators:
            ds=[];allhits=[]
            for z in cohort:
                hits=[x['rl']-x[ctrl] for x in ledger[z['key'],z['checkpoint']].values()]
                ds.append(100*st.mean(hits));allhits+=hits
            margin=1 if ctrl=='sft' else 0
            audit.append(dict(step=step,position=pos,control=ctrl,sites=len(ds),n=len(allhits),
                **avg(ds),**count(ds),gained=sum(v>0 for v in allhits),displaced=sum(v<0 for v in allhits),
                net=sum(allhits),micro_pp=100*st.mean(allhits),
                first_pp=100*st.mean(float(z['initial']) for z in cohort) if ctrl=='sft' else '',
                primary=int(pos==2 and step==0),pass_lb=int(avg(ds)['one_sided_lb']>margin)))
write('replication',audit)
print('PRIMARY',audit[:3],flush=True)
# A rule may incur at most one switch per community, with zero incremental
# credit for abstentions. Each switch measures only one additional block.
policy=[];individual=[]
for split,rows in [('initial_choice',list(dmap.values())),('initial_generation',[z for z in dec if z['task']=='generation']),('new_choice',[z for z in new if z['key'] in strict]),('all_refits',new)]:
    groups=collections.defaultdict(list)
    for z in rows:groups[z['key']].append(z)
    if len(groups)<2:continue
    for mode in ['fixed1','fixed2','fixed4','fixed8','point','eligible','alert','loss','perm']:
        gains=[];used=[];n=0;plus=0;minus=0;net=0
        for key,rr in sorted(groups.items()):
            rr.sort(key=lambda r:int(r['position']))
            assert [int(r['position']) for r in rr]==[1,2,4,8]
            use=next((z for z in rr if (mode=='fixed'+z['position'] if mode.startswith('fixed') else int(z[mode]))),None)
            if use:
                d=delta(use,'sft');used.append(d);n+=int(use['n']);net+=d*int(use['n'])/100
                plus+=int(use['plus']);minus+=int(use['minus'])
            else:d=0
            gains.append(d)
            individual.append(dict(split=split,rule=mode,key=key,position=use['position'] if use else '',k=use['checkpoint'] if use else '',gain_pp=d))
        policy.append(dict(split=split,rule=mode,sites=len(groups),switches=len(used),**count(used),
             **avg(gains),conditional_pp=st.mean(used) if used else '',reviewed=n,plus=plus,minus=minus,net=round(net,5)))
write('first_action',policy);write('by_site',individual)
cost=[]
for tk in ('generation','choice'):
    for m in (128,64,32):
        s=[r for r in timings if r['task']==tk and int(r['step'])==m]
        if not s:continue
        for arm in ['sft','rl']:
            z=[float(r['seconds']) for r in s if r['arm']==arm]
            cost.append(dict(task=tk,block=m,arm=arm,updates=len(z),median_seconds=st.median(z),seconds=sum(z)))
write('times',cost)
print('Coverage',collections.Counter(r['status'] for r in coverage),'holdout records',sum(map(len,ledger.values())))
