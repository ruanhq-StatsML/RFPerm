# Independent follow-up after a first-holdout lead for OpenAssistant at 512.
# Fixed contrast at that checkpoint vs SFT, freeze and direct reward. Other checks descriptive.
"""Public preference panel. All data stay in the runner; publish only aggregate statistics."""
import re,sys,os,json,hashlib,collections,html,urllib.request as ur,urllib.parse as up,gzip,io,time,csv,subprocess,shutil,math
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer

BASE=Path.cwd()
ROOT=BASE/'results'
ROOT.mkdir(exist_ok=True)
TK=AutoTokenizer.from_pretrained('input/lm',local_files_only=True)
H4='HuggingFaceH4/stack-exchange-preferences'
HREV='c7bda74048748f55749cd663c3d8d1025a841fd9'
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def request(url):
    for attempt in range(3):
        try:
            with ur.urlopen(ur.Request(url,headers={'User-Agent':'RFPerm-research/0.1'}),timeout=90) as h:
                return h.read()
        except Exception as e:
            if attempt==2 or getattr(e,'code',None) in (401,403,404):raise
            time.sleep(5*(attempt+1))
def text(s):return ' '.join((s or '').split())
def clean(s):return text(html.unescape(re.sub(r'<[^<>]{1,400}>',' ',s or '')))
def records(s,b):
    sid=s['id']
    if s['path'].endswith('.gz'):
        for line in gzip.GzipFile(fileobj=io.BytesIO(b)):
            if not line.strip():continue
            r=json.loads(line)
            if sid=='nvidia/HelpSteer2':
                if r.get('split')!='train':continue
                p=r['prompt'];a=r['response_1'];c=r['response_2'];d=r['preference_strength']
            else:
                p='\n'.join(str(z['content']) for z in r['context']);a=r['response1'];c=r['response2'];d=r['overall_preference']
            if d: yield p,a,c,int(d>0)
        return
    f=pq.ParquetFile(io.BytesIO(b))
    def read(cols):
        for rows in f.iter_batches(512,columns=cols):yield from rows.to_pylist()
    if sid==H4:
        for r in read(['question','answers']):
            options=r['answers']
            pos=[q for q in options if q.get('selected') is True]
            neg=[q for q in options if q.get('selected') is False]
            if len(pos)!=1 or not neg:continue
            # Fix the distractor without using votes or posting order.
            yield clean(r['question']),clean(pos[0]['text']),clean(min(neg,key=lambda z:sha(z['text'] or ''))['text']),0
    elif sid=='allenai/multipref':
        for r in read(['text','completion_a','completion_b','normal_worker_annotations','expert_worker_annotations']):
            votes=collections.Counter((q.get('overall_pref') or 'Tie').split('-')[0] for q in (r['normal_worker_annotations'] or [])+(r['expert_worker_annotations'] or []))
            if max(votes['A'],votes['B'])>max(votes['Tie'],min(votes['A'],votes['B'])):
                yield r['text'],r['completion_a'],r['completion_b'],int(votes['B']>votes['A'])
    elif sid=='OpenAssistant/oasst2':
        prompts={};answers=collections.defaultdict(list)
        for r in read(['message_id','parent_id','text','rank','role','deleted','synthetic']):
            if r['deleted'] or r['synthetic'] or not r['text']:continue
            if r['role']=='prompter' and r['parent_id'] is None:prompts[r['message_id']]=r['text']
            if r['role']=='assistant' and r['rank'] is not None:answers[r['parent_id']].append((int(r['rank']),r['text']))
        for k,p in prompts.items():
            v=sorted(answers.get(k,[]),key=lambda r:sha(r[1]))
            if len(v)>1 and v[0][0]!=v[1][0]:
                yield p,v[0][1],v[1][1],int(v[1][0]<v[0][0])
    elif sid.startswith('geyang627/'):
        group=collections.defaultdict(list)
        for r in read(['question','response','human_rating']):
            if r['response'] and r['human_rating'] is not None:group[r['question']].append((r['response'],float(r['human_rating'])))
        for k,v in group.items():
            v=sorted(v,key=lambda q:sha(q[0]))
            if len(v)>1 and v[0][1]!=v[1][1]:
                yield k,v[0][0],v[1][0],int(v[1][1]>v[0][1])
    elif sid=='openai/webgpt_comparisons':
        for r in read(['question','answer_0','answer_1','score_0','score_1']):
            if r['score_0']!=r['score_1']:yield r['question']['full_text'],r['answer_0'],r['answer_1'],int(r['score_1']>r['score_0'])
    else:raise ValueError('unrecognized corpus')
def prepare(s):
    sid=s['id'];loc='https://huggingface.co/datasets/'+sid+'/resolve/'+s['rev']+'/'+up.quote(s['path'],safe='/')
    b=request(loc)
    digest=sha(b)
    if s.get('sha'):assert digest==s['sha'],'source change'
    s['sha']=digest
    raw={};count=0
    for p,a,c,y in records(s,b):
        count+=1
        p,a,c=map(text,(p,a,c))
        if not p or not a or not c or a.casefold()==c.casefold():continue
        h=sha('2451|'+p.casefold())
        if h in raw:continue
        # Randomize sides by prompt digest. No winner, site, vote, worker or source-order features.
        if int(h[-1],16)%2:a,c,y=c,a,1-y
        raw[h]=(p,a,c,y)
        if len(raw)==12500:break
    del b
    seen=set();data=[];ids=sorted(raw)
    tag=TK.encode('\nAnswer:',add_special_tokens=False)
    for start in range(0,len(ids),128):
        keys=ids[start:start+128]
        ts=TK([item for h in keys for item in (raw[h][0][:12000],' '+raw[h][1][:400],' '+raw[h][2][:400])],add_special_tokens=False,verbose=False)['input_ids']
        for i,h in enumerate(keys):
            p,a,c=ts[3*i:3*i+3]
            if len(p)<4 or min(len(a),len(c))<16 or a[:16]==c[:16]:continue
            # Use a fixed prompt length for the frozen causal LM.
            n=64-len(tag)
            p=([TK.eos_token_id]*(n-len(p))+p if len(p)<=n else p[:30]+p[-(n-30):])+tag
            pair=tuple(sorted((tuple(a[:16]),tuple(c[:16]))))
            if tuple(p) in seen or pair in seen:continue
            seen.update([tuple(p),pair])
            data.append([p,[a[:16],c[:16]],raw[h][3]])
            if len(data)==3072:break
        if len(data)==3072:break
    s.update(screened=count,unique_scanned=len(raw),eligible_up_to_cap=len(data))
    return data

def send(dest,name,row):
    f=dest/(name+'.csv')
    new=not f.exists()
    with f.open('a',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(row))
        if new:w.writeheader()
        w.writerow(row)
def patch(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)
def execute(s,data):
    div=1 if len(data)>=2048 else 2 if len(data)>=1024 else 4 if len(data)>=512 else 8 if len(data)>=256 else None
    if not div:return False
    begin=time.monotonic()
    n=2048//div
    # Freeze every training/dev row. Remove the original holdout before scoring.
    old=next(z for z in csv.DictReader(Path("panel/human/sources.csv").open()) if z["key"]==s["key"])
    assert int(old["total"])==n and old["sha"]==s["sha"]
    extra=data[n:n+1024//div]
    if len(extra)<160:return False
    data=data[:n]+extra
    assert n==2048
    d=BASE/'current'
    d.mkdir(exist_ok=True)
    if not (d/'input').exists():(d/'input').symlink_to(BASE/'input',target_is_directory=True)
    out=d/'out'
    if out.exists():shutil.rmtree(out)
    out.mkdir()
    (d/'data.json').write_text(json.dumps(data))
    f=(BASE/'features.py').read_text()
    # Reuse the audited feature extractor and finite-action / token updates.
    f=f[:f.index('M=128')]+f"""M={128//div}
CK=[M,M*2,M*4,M*8]
ROLES={{'rm':{256//div},'ref':M,'stream':CK[-1]+M,'dev':{192//div},'test':{320+len(extra)}}}
assert LM.num_parameters()==14067712
tag=TK.encode('\\nAnswer:',add_special_tokens=False)
post,resp,label=tuple(t.tensor(x) for x in zip(*json.loads(Path('data.json').read_text())))
"""+f[f.index('rng={};k=0'):]
    (d/'features.py').write_text(f)
    # Same fitted weights for both sets, evaluate the original holdout before the new one.
    train=(BASE/'train.py').read_text()
    train=train.replace("test=evaluate('test')","""full=rng['test']
rng['test']=slice(full.start,full.start+320)
test=evaluate('test')
Path('out/test.csv').rename('out/check_first.csv')
Path('out/test_pairs.csv').rename('out/check_first_pairs.csv')
rng['test']=slice(full.start+320,full.stop)
test=evaluate('test')""")
    (d/'train.py').write_text(train)
    mon=patch((BASE/'monitor.R').read_text(),'length(a)==512,length(b)==128',f'length(a)=={128//div},length(b)=={128//div}')
    (d/'monitor.R').write_text(mon)
    for cmd in [[sys.executable,'-B','train.py'],['Rscript','monitor.R']]:
        done=subprocess.run(cmd,cwd=d,capture_output=True,timeout=450)
        if done.returncode:
            # No raw text or user identifiers in the log.
            print('FAILED',s['key'],cmd[-1],re.findall(r'line \d+|[A-Za-z]+Error',done.stderr.decode('utf-8','replace'))[-8:])
            raise RuntimeError('model or verifier failed')
    def read(name):return list(csv.DictReader((out/(name+'.csv')).open()))
    rows=read('test');dev=read('dev');alerts=read('rfperm')
    assert len(rows)==len(dev)==len(alerts)==8
    olddev=[z for z in csv.DictReader(Path('panel/human/dev.csv').open()) if z['key']==s['key']]
    assert len(olddev)==len(dev)
    # Preserve the original equality criterion. Label any unlocked result as a separate fit.
    prior_test=[z for z in csv.DictReader(Path('panel/human/test.csv').open()) if z['key']==s['key']]
    for subset,oldrows,newrows in [('dev',olddev,dev),('test',prior_test,read('check_first'))]:
        for prev,new in zip(oldrows,newrows):
            assert new['task']==prev['task'] and new['checkpoint']==prev['checkpoint']
            send(ROOT,'trace',dict(key=s['key'],task=prev['task'],checkpoint=prev['checkpoint'],split=subset,
                 pre_delta=prev['delta'],re_delta=new['delta'],delta_mismatch=abs(float(prev['delta'])-float(new['delta'])),
                 pre_acc=prev['rl'],re_acc=new['rl'],pre_sft=prev['sft'],re_sft=new['sft'],
                 prev_decision=prev.get('eligible',''),new_decision=new.get('eligible','')))
    same=all(abs(float(a['delta'])-float(z['delta']))<1e-6 and a['eligible']==z['eligible'] for a,z in zip(olddev,dev))
    print('STRICT REPLICATION',s['key'],same,flush=True)
    s['strict_replication']=int(same)
    for task in ['generation','choice']:
        for k in [128//div,256//div,512//div,1024//div]:
            vv=[r for r in read('test_pairs') if r['task']==task and int(r['checkpoint'])==k]
            assert len(vv)==len(extra)
            for ctrl in ['sft','freeze','rm']:
                ds=[float(r['rl'])-float(r[ctrl]) for r in vv]
                avg=sum(ds)/len(ds)
                se=math.sqrt(sum((x-avg)**2 for x in ds)/(len(ds)-1)/len(ds))
                send(ROOT,'comparators',dict(key=s['key'],task=task,k=k,versus=ctrl,n=len(ds),plus=sum(x>0 for x in ds),minus=sum(x<0 for x in ds),net=avg,lb=avg-1.96*se,ub=avg+1.96*se))
    roll=read('rollouts');draws=sum(int(z['draws']) for z in roll)
    assert draws==3072//div and sum(int(z['tokens']) for z in roll)==16*draws
    key=dict(key=s['key'],kind=s['kind'],total=len(data),step=128//div)
    timing=read('timing')
    for name,items in [('test',rows),('dev',dev),('rfperm',alerts),('timing',timing)]:
        for row in items:send(ROOT,name,{**key,**row})
    with gzip.open(ROOT/'paired.csv.gz','at',newline='') as handle:
        w=csv.writer(handle)
        for subset in ['dev','test']:
            for r in read(subset+'_pairs'):
                w.writerow([s['key'],subset,r['task'],r['checkpoint'],r['index'],r['freeze'],r['sft'],r['rl'],r['rm'],r['d_nll']])
    send(ROOT,'sources',{**key,**s,'draws':draws,'rollout_tokens':16*draws,'measured_seconds':round(time.monotonic()-begin,3)})
    (d/'data.json').unlink()
    return True
def run(spec):
    spec['sources']=[s for s in spec['sources'] if s['key'] in ('HelpSteer3','webgpt_comparisons')]
    target=len(spec['sources'])
    ix=0
    for src in spec['sources']:
        s=src.copy()
        try:
            data=prepare(s)
            if not execute(s,data):
                print('SMALL',s['key'],len(data))
                send(ROOT,'pending',dict(key=s['key'],reason='too few usable pairs',code=len(data)))
                continue
            ix+=1;print('VERIFIED',ix,s['key'],len(data),flush=True)
        except Exception as e:
            import traceback
            print('LINES',[z.lineno for z in traceback.extract_tb(e.__traceback__)])
            send(ROOT,'pending',dict(key=s['key'],reason=type(e).__name__,code=getattr(e,'code','')))
            print('PENDING',s['key'],type(e).__name__,getattr(e,'code',''),flush=True)
        if ix>=target:break
    print('PANEL',ix,target)
    assert ix
if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text()))
