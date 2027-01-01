"""Reconstruct the public score table from all paired decisions. No test-set fitting."""
from pathlib import Path
import csv, gzip, collections, json, math, statistics, hashlib
report=Path("report");report.mkdir(exist_ok=True)
def get(d,k):
    with (Path(d)/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def write(k,a):
    with (report/(k+'.csv')).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def check_hash(d):
    for l in (Path(d)/"SHA256SUMS").read_text().splitlines():
        h,name=l.split(None,1)
        assert hashlib.sha256((Path(d)/name).read_bytes()).hexdigest()==h,name
def stats(rows):
    delta=[v[2]-v[1] for v in rows]
    return dict(n=len(rows),freeze=statistics.mean(v[0] for v in rows),sft=statistics.mean(v[1] for v in rows),rl=statistics.mean(v[2] for v in rows),direct_reward=statistics.mean(v[3] for v in rows),
                delta=statistics.mean(delta),plus=sum(u>1e-9 for u in delta),minus=sum(u< -1e-9 for u in delta),equal=sum(abs(u)<=1e-9 for u in delta),
                vs_freeze=statistics.mean(v[2]-v[0] for v in rows))
def checkrow(r,rows,dev):
    assert set(rows)==set(range(int(r['n'])))
    val=list(rows.values())
    for k,v in stats(val).items():assert abs(float(r[k])-v)<1e-6,(k,r,v)
    assert abs(statistics.mean(u[4] for u in val)-float(r['rl_loss'])+float(r['sft_loss']))<1e-6
    d=[u[2]-u[1] for u in val]
    lb=statistics.mean(d)-(2.734368786533176 if dev else 1.959964)*statistics.stdev(d)/math.sqrt(len(d))
    assert abs(float(r['lower'])-lb)<1e-6
    if dev:
        assert int(r['eligible'])==int(float(r['lower'])>.01 and float(r['low_freeze'])>0 and (r['task']=='choice' or float(r['rl_loss'])-float(r['sft_loss'])<=.05))
def verify(d):
    check_hash(d)
    groups=collections.defaultdict(dict)
    with gzip.open(Path(d)/'paired.csv.gz','rt') as f:
        for key,part,task,k,i,*q in csv.reader(f):
            w=groups[key,part,task,k]
            assert int(i) not in w and len(q)==5
            w[int(i)]=list(map(float,q))
    seen=0
    for part in ['test','dev']:
        for r in get(d,part):
            rows=groups.pop((r['key'],part,r['task'],r['checkpoint']))
            checkrow(r,rows,part=='dev')
            seen+=len(rows)
    assert not groups
    return seen
def f(d):return float(d)
def mean(rows,key):return statistics.mean(f(u[key]) for u in rows)
def summary(rows,**key):
    n=len(rows);p=[100*f(r['delta']) for r in rows]
    return {**key,'contexts':n,'n_test_appearances':sum(int(a['n']) for a in rows),
      'freeze':100*mean(rows,'freeze'),'sft':100*mean(rows,'sft'),'rlhf':100*mean(rows,'rl'),
      'gain_pp':statistics.mean(p),'median_pp':statistics.median(p),'vs_frozen_pp':100*mean(rows,'vs_freeze'),
      'rl_minus_direct_pp':100*(mean(rows,'rl')-mean(rows,'direct_reward')),'wins':sum(i>1e-6 for i in p),
      'ties':sum(abs(i)<=1e-6 for i in p),'losses':sum(i< -1e-6 for i in p),
      'loss_change':mean(rows,'rl_loss')-mean(rows,'sft_loss')}
audits={}
sites=[]
sources=[]
rr=[]
for d in ['sites/RFPerm-sites-0','sites/RFPerm-sites-1','human','extra','trace']:
    audits[d]=verify(d)
    if d.startswith("sites"):
        sites+=get(d,'test');sources+=get(d,'sources');rr+=get(d,'rfperm')
    print('CHECKED',d,audits[d],flush=True)
assert len(sources)==len({r["key"] for r in sources})==len({r['sha'] for r in sources})==109
assert len(sites)==len(rr)==109*8
write('sources109',sorted(sources,key=lambda z:z['key']))
write('sites109',[{**r,'position':int(r['checkpoint'])//int(r['step'])} for r in sites])
summaryrows=[]
for size in [0]+sorted(set(int(r['step']) for r in sites),reverse=True):
    for t in ['choice','generation']:
        for j in [1,2,4,8]:
            subset=[r for r in sites if r['task']==t and int(r['checkpoint'])==int(r['step'])*j and size in (0,int(r['step']))]
            summaryrows.append(summary(subset,task=t,block=size,position=j))
write('checkpoint',summaryrows)
def details(d):
    orig=get(d,'test');D=get(d,'dev');A=get(d,'rfperm')
    out=[]
    key=lambda r:(r['key'],r['task'],r['checkpoint'])
    dmap={key(r):r for r in D}
    amap={key(r):r for r in A}
    assert len(dmap)==len(D)==len(orig)==len(amap)==len(A)
    for x in orig:
        y=dmap[key(x)];a=amap[key(x)]
        assert all(x[k]==y[k]==a[k] for k in ['key','task','checkpoint'])
        out.append({**x,'dev_gain':y['delta'],'dev_pass':y['eligible'],'rfperm_p':a['p'],'rfperm_flag':a['flag']})
    return out
orig=details('human'); follow=details('extra')+details('trace')
assert len(orig)==len(follow)==48
write('human_first',orig);write('human_followup',follow)
write('followup_contrasts',get('extra','comparators')+get('trace','comparators'))
if '--sites-only' in __import__('sys').argv:
    print('Independent source and community audits only',audits)
    raise SystemExit
d=Path('../long')
check_hash(d)
dur=get(d,'duration')
audit=json.loads((d/'audit.json').read_text())
assert sum(f(x['seconds']) for x in dur)>=7200
assert len(dur)==3*len(set(x['partition_seed'] for x in dur))==audit['configurations']
ls=get(d,'test')
assert len(ls)==len(dur)*8
nlong=0
for row in dur:
    with gzip.open(d/('run'+row['partition_seed']+'_'+row['tokens']+'.csv.gz'),'rt') as fp:
        groups=collections.defaultdict(dict)
        for item in csv.DictReader(fp):
            groups[item['task'],item['checkpoint']][int(item['index'])]=[float(item[z]) for z in ('freeze','sft','rl','rm','d_nll')]
    for r in ls:
        if row['partition_seed']!=r['partition_seed'] or row['tokens']!=r['tokens']:continue
        rows=groups.pop((r['task'],r['checkpoint']))
        checkrow(r,rows,False)
        nlong+=len(rows)
    assert not groups
audits['lengths_test']=nlong
longtab=[]
for t in ['generation','choice']:
    for size in [8,16,24]:
        for k in [128,256,512,1024]:
            take=[r for r in ls if r['task']==t and int(r['tokens'])==size and int(r['checkpoint'])==k]
            longtab.append(summary(take,task=t,tokens=size,checkpoint=k))
write('lengths',longtab)
q=dict(pair_appearances=audits,matched=audit,sites=109,site_pairs=sum(int(r['total']) for r in sources),
       site_trajectories=sum(int(r['draws']) for r in sources),
       site_tokens=sum(int(r['rollout_tokens']) for r in sources),site_flags=sum(r['flag']=='TRUE' for r in rr),
       direct_initial_n=sum(int(r['total']) for r in get('human','sources')),direct_followup_n=sum(int(r['n']) for r in follow if r['task']=='choice')//4,
       site_gate=sum(int(r['eligible']) for i in [0,1] for r in get('sites/RFPerm-sites-'+str(i),'dev')),
       length_gate=sum(int(r['eligible']) for r in get(d,'dev')),
       length_flags=sum(r['flag']=='TRUE' for r in get(d,'rfperm')))
print(q,flush=True)
(report/'audit.json').write_text(json.dumps(q,indent=2)+'\n')
