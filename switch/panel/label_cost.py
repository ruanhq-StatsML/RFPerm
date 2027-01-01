"""Exact disagreement accounting for a *fixed* set of binary candidate policies.
All source labels were already observed. Costs here are hypothetical future
manual labels for paired accuracy contrasts, never actual money saved.
"""
import csv,gzip,statistics as st,math,random
from pathlib import Path
from collections import defaultdict
from itertools import combinations
D=Path('report')
def get(k):
    with (D/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def write(k,items):
    with (D/(k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
identity={z['key']:z for z in get('identity')}
first=get('by_site')
records=defaultdict(list)
for j in range(2):
    p=Path('confirmation/RFPerm-confirmation-'+str(j))
    with gzip.open(p/'confirmation.csv.gz','rt') as f:
        for site,k,i,fz,s,r,m in csv.reader(f):
            records[site,int(k)].append(dict(freeze=float(fz),sft=float(s),rl=float(r),rm=float(m)))
def stats(x):
    avg=st.mean(x)
    se=st.stdev(x)/math.sqrt(len(x))
    return dict(mean_pp=avg,lo95=avg-1.96*se,hi95=avg+1.96*se)
def boot(d):
    rng=random.Random(2451)
    draws=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return dict(bootstrap_lo=draws[249],bootstrap_hi=draws[9749])
budget=[];gap=[];per=[];matrix=[];planning=[]
for split,rules in [('new_choice',{'verified'}),('all_refits',{'verified','refit'})]:
    keys=sorted(k for k,r in identity.items() if r['status'] in rules)
    orig={z['key']:z for z in get('confirmation') if int(z['position'])==2 and z['key'] in keys}
    assert set(orig)==set(keys)
    sets={k:records[k,int(orig[k]['checkpoint'])] for k in keys}
    assert all(len(x)==int(orig[k]['n']) for k,x in sets.items())
    # In a binary pair with tie worth half, unequal credit is equivalent
    # to a different choice (including exactly one policy choosing a tie).
    ctrls=['sft','freeze','rm']
    for size in (1,2,3):
        for cs in combinations(ctrls,size):
            n=0;need=0
            for k,v in sets.items():
                use=[i for i in v if any(i[c]!=i['rl'] for c in cs)]
                for c in cs:
                    assert sum(i['rl']-i[c] for i in v)==sum(i['rl']-i[c] for i in use)
                n+=len(v);need+=len(use)
                per.append(dict(split=split,key=k,controls='+'.join(cs),n=len(v),needed=len(use),saved=len(v)-len(use)))
            budget.append(dict(split=split,controls='+'.join(cs),sites=len(keys),n=n,needed=need,saved=n-need,share=need/n))
    for ctrl in ctrls:
        ds=[100*st.mean(i['rl']-i[ctrl] for i in v) for v in sets.values()]
        matrix.append(dict(split=split,contrast='vs_'+ctrl,sites=len(keys),**stats(ds),**boot(ds)))
    acts={r:{q['key']:q for q in first if q['split']==split and q['rule']==r} for r in ('loss','perm')}
    for t in acts:assert set(acts[t])==set(keys)
    ds=[float(acts['perm'][k]['gain_pp'])-float(acts['loss'][k]['gain_pp']) for k in keys]
    gap.append(dict(split=split,sites=len(keys),**stats(ds),**boot(ds),improved=sum(x>1e-7 for x in ds),
        worsened=sum(x< -1e-7 for x in ds),changed=sum(acts['perm'][k]['position']!=acts['loss'][k]['position'] for k in keys)))
    # Planning illustration only. Fix disagreement share, iid labels, one
    # future two-action comparison, no gate multiplicity in this illustration.
    pairs=[i for v in sets.values() for i in v]
    q=sum(i['rl']!=i['sft'] for i in pairs)/len(pairs)
    for excess in [.005,.01,.02]:
        # Need q*E[D|disagree] to exceed margin by excess. Bound variance on
        # disagreements by 1. Same idea under uniform sampling with Var(D)<=q.
        k=(1.644853627+.841621234)**2/excess**2
        planning.append(dict(split=split,q=q,excess_pp=excess*100,uniform=math.ceil(k*q),disagreement_only=math.ceil(k*q*q)))
write('review_budget',budget);write('review_sites',per);write('policy_gap',gap)
write('sensitivity',matrix);write('planning',planning)
print(budget[:7],gap,planning[:3],flush=True)
