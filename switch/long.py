"""Regression exercise for RFPerm under repeated post-training decisions.
The unit for counting corpora is OpenAI TL;DR (one), not a split or prefix.
Runs the existing switch implementation without modifying its source files."""
import csv, gzip, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path.cwd()
OUT=ROOT/'long'
OUT.mkdir(exist_ok=True)
def send(name,record):
    dst=OUT/(name+'.csv')
    new=not dst.exists()
    with dst.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(record))
        if new:w.writeheader()
        w.writerow(record)
def one(seed,length):
    settings=dict(corpus='openai/summarize_from_feedback',partition_seed=seed,tokens=length)
    name=f'run{seed}_{length}'
    wd=ROOT/'local'
    wd.mkdir(exist_ok=True)
    if not (wd/'input').exists():(wd/'input').symlink_to(ROOT/'input',target_is_directory=True)
    dest=wd/'out'
    if dest.exists():shutil.rmtree(dest)
    dest.mkdir()
    src=Path('features.py').read_text()
    for old,new in [('SEED=2451',f'SEED={seed}'),('T=16',f'T={length}'),
                    ('min(len(u),len(v))<T or u[:T]==v[:T]','min(len(u),len(v))<24 or u[:8]==v[:8]'),
                    ('tuple(u[:T]),tuple(v[:T])','tuple(u[:8]),tuple(v[:8])'),
                    ('hidden,mass,logs,feat=precompute()','timer=time.monotonic()\nhidden,mass,logs,feat=precompute()')]:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    (wd/'features.py').write_text(src)
    tr=Path('train.py').read_text()
    (wd/'train.py').write_text(tr+"\nPath('measured').write_text(str(time.monotonic()-timer))\n")
    subprocess.run([sys.executable,'-B','train.py'],cwd=wd,check=True)
    subprocess.run(['Rscript','../monitor.R'],cwd=wd,check=True)
    elapsed=float((wd/'measured').read_text())
    for fname in ['test','dev','rfperm','timing']:
        rows=list(csv.DictReader((dest/(fname+'.csv')).open()))
        assert len(rows)>=8
        for r in rows:send(fname,{**settings,**r})
    with gzip.open(OUT/(name+'.csv.gz'),'wt',newline='') as f:
        f.write((dest/'test_pairs.csv').read_text())
    flow=json.loads((dest/'flow.json').read_text())
    count=list(csv.DictReader((dest/'rollouts.csv').open()))
    out={**settings,'seconds':elapsed,**flow['roles'],'draws':sum(int(t['draws']) for t in count),
         'sampled_tokens':sum(int(t['tokens']) for t in count)}
    assert out['draws']==3072 and out['sampled_tokens']==3072*length
    send('duration',out)
    print('COMPLETE',out,flush=True)
    return elapsed
def elapsed():
    return sum(float(r['seconds']) for r in csv.DictReader((OUT/'duration.csv').open())) if (OUT/'duration.csv').exists() else 0.
def run():
    # Stop only at a complete set of three matched lengths, based solely on elapsed compute.
    index=sum(1 for _ in csv.DictReader((OUT/'duration.csv').open()))//3 if (OUT/'duration.csv').exists() else 0
    while elapsed()<7200:
        for length in [16,8,24]:
            one(2451+index,length)
        index+=1
        print('BLOCK',index,elapsed(),flush=True)
        if sys.argv[1]=='first':break
    rows=list(csv.DictReader((OUT/'duration.csv').open()))
    assert len(rows)==len(set((x['partition_seed'],x['tokens']) for x in rows))
    for i in range(0,len(rows),3):
        assert len(set(tuple(r[x] for x in ['partition_seed','dev','test','rm','ref','stream']) for r in rows[i:i+3]))==1
    if sys.argv[1]!='first':
        assert elapsed()>=7200
        (OUT/'audit.json').write_text(json.dumps(dict(inference_training_scoring_seconds=elapsed(),corpora=1,
           matched_triplets=len(rows)//3,configurations=len(rows),sampled_tokens=sum(int(r['sampled_tokens']) for r in rows),
           observed_episodes_not_independent=True),indent=2)+'\n')
        print((OUT/'audit.json').read_text())
if __name__=='__main__':run()
