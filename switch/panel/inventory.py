"""Inspect public schema and count eligible human answers. Never print prompt or response text."""
from pathlib import Path
import urllib.request as ur,urllib.parse as up,hashlib,os,time
import gzip,json,collections,re,shutil
import pyarrow.parquet as pq
def data(url):
    with ur.urlopen(ur.Request(url,headers={'User-Agent':'RFPerm-research/0.1'}),timeout=100) as resp:
        return resp.read()
def catalog(id):
    z=json.loads(data('https://huggingface.co/api/datasets/'+id+'?blobs=true'))
    return z['sha'],{s['rfilename']:s.get('size',0) for s in z['siblings']}
def get(id,sha,path):
    return data('https://huggingface.co/datasets/'+id+'/resolve/'+sha+'/'+up.quote(path))
def schema(obj):
    if isinstance(obj,dict):return {k:schema(v) for k,v in list(obj.items())[:30]}
    if isinstance(obj,list):return [schema(obj[0])] if obj else []
    return type(obj).__name__
def scan(id,key,read=True):
    sha,db=catalog(id)
    files=[p for p in sorted(db) if re.search(key,p)]
    print('SOURCE',id,sha,len(files),[(f,db[f]) for f in files[:5]])
    if not files:return
    if id.startswith('HuggingFaceH4/'):
        group=collections.defaultdict(list)
        for f in files:
            parts=f.split('/')
            if len(parts)==3 and 'meta' not in parts[1].split('.'):group[parts[1]].append(f)
        print('SITES',len(group),sum(db[v[0]] for v in group.values())/1e9,'GB',sum(1 for v in group.values() if db[v[0]]<60000000))
        print('HOSTS',','.join(sorted(group)))
        files=[group['academia.stackexchange.com'][0]]
    if not read or db[files[0]]>155000000:return
    p=files[0];b=get(id,sha,p)
    print('INPUT',id,sha,p,len(b),hashlib.sha256(b).hexdigest())
    if p.endswith('parquet'):
        Path('tmp.parquet').write_bytes(b);f=pq.ParquetFile('tmp.parquet')
        print('SCHEMA',id,f.metadata.num_rows,schema(next(f.iter_batches(1)).to_pylist()[0]))
        if id.startswith('HuggingFaceH4/'):
            rows=next(f.iter_batches(2000,columns=['answers'])).to_pylist()
            print('ACCEPTED',collections.Counter(sum(bool(x.get('selected')) for x in r['answers']) for r in rows))
        if id.startswith('allenai/'):
            aa=next(f.iter_batches(300)).to_pylist()
            for k in ['human_overall_binarized','tie_is_common']:
                print('AGGREGATE',k,collections.Counter(str(x.get(k))[:8] for x in aa).most_common(6))
    elif p.endswith('gz'):
        rows=[json.loads(line) for line in gzip.decompress(b).splitlines() if line.strip()]
        print('SCHEMA',id,len(rows),schema(rows[0]))
        print('LABELS',collections.Counter(str(r.get('overall_preference',r.get('preference_strength')))[:8] for r in rows).most_common(10))
if __name__=='__main__':
    for id,key,r in [
        ('HuggingFaceH4/stack-exchange-preferences',r'^data/.*\.parquet$',True),
        ('nvidia/HelpSteer2','preference.*gz$',True),('nvidia/HelpSteer3','^preference/.*gz$',True),
        ('allenai/multipref','train.*parquet$',True),('OpenAssistant/oasst2','train.*parquet$',True),
        ('openai/webgpt_comparisons','parquet|json',False),
        ('geyang627/CARE_multilingual_preferences','parquet$',True),
        ('facebook/community-alignment-dataset','parquet$',False),
        ('openai/summarize_from_feedback','comparisons',False)]:
        try:scan(id,key,r)
        except Exception as e:print('UNAVAILABLE',id,type(e).__name__,getattr(e,'code',None))
