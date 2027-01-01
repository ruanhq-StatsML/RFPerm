"""Evaluate separate source communities. Count one H4 release, never its shards as different releases."""
from study import *
import traceback
def sources():
    try:manifest=json.loads(request('https://huggingface.co/api/datasets/'+H4+'?blobs=true'))
    except Exception:manifest={}
    if manifest.get('sha')!=HREV:
        manifest=json.loads(request('https://huggingface.co/api/datasets/'+H4+'/revision/'+HREV+'?blobs=true'))
    assert manifest['sha']==HREV
    hosts={}
    for v in manifest['siblings']:
        f=v['rfilename']; parts=f.split('/')
        if len(parts)!=3 or parts[0]!='data' or not re.fullmatch('train-00000-of-[0-9]+.parquet',parts[2]):continue
        hostname=parts[1].lower()
        if 'meta' in hostname.split('.'):continue
        seen=hostname.split('.')[0]
        if seen in {'bioinformatics','biology','crypto','security','reverseengineering','tor','chemistry','bitcoin','monero','ethereum','politics','medicalsciences','health'}:continue
        assert hostname not in hosts
        hosts[hostname]=dict(key=hostname,kind='accepted',id=H4,rev=HREV,path=f,size=v.get('size') or 0,sha=(v.get('lfs') or {}).get('sha256',''))
    assert len(hosts)>130,len(hosts)
    return sorted(hosts.values(),key=lambda q:(-q['size'],q['key']))
def collect():
    p=Path('results')/'queue.json'
    if not p.exists():
        h=sources()
        queue=h[int(sys.argv[1])::2]
        p.write_text(json.dumps(queue,indent=2)+'\n')
    queue=json.loads(p.read_text())
    def items(fname):
        x=ROOT/(fname+'.csv')
        return list(csv.DictReader(x.open())) if x.exists() else []
    completed=items('sources')
    used={z['key'] for z in completed+items('pending')}
    requested=int(sys.argv[2])
    left=requested-len(completed)
    if left>0:
        candidates=[z for z in queue if z['key'] not in used]
        run(dict(count=left,sources=candidates[:8] if requested==1 else candidates))
    done=items('sources')
    assert len(done)==len(set(r['key'] for r in done))==len(set(r['sha'] for r in done))
    assert len(done)==len(items('test'))//8==len(items('dev'))//8==len(items('rfperm'))//8
    print('VERIFIED TO DATE',len(done),'of',requested,flush=True)
    if len(done)<requested:print('SOURCE SHORTFALL',requested-len(done))
if __name__=='__main__':collect()
