"""Prepare only the public VideoFeedback human rating panel, never images/chats."""
from pathlib import Path
from collections import Counter
import csv, re, unicodedata, hashlib, json
import pyarrow.parquet as pq
p = Path("input/test.parquet")
digest = hashlib.sha256(p.read_bytes()).hexdigest()
assert digest == '028fccd2aa6aa02f3938ff547d617eb23de01d8c9cb734a8bf1b79d4dc2959bb'
features = ['visual quality','dynamic degree','text-to-video alignment','factual consistency']
fields = ['id','text prompt'] + features + ['temporal consistency']
def key(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC',s or '').casefold()).strip()
table = pq.read_table(p, columns=fields)
assert table.num_rows == 680 and table.column_names == fields
items = table.to_pylist()
counts = Counter(raw=len(items), nonnumeric=0, leading_zero=0, missing_prompt=0, invalid=0, duplicate_prompt=0)
identities=set()
groups={}
for t in items:
    ident=t['id']
    assert isinstance(ident,str) and len(ident)==7 and ident not in identities, "invalid or repeated source ID"
    identities.add(ident)
    counts['nonnumeric']+=int(not ident.isdecimal())
    counts['leading_zero']+=int(ident.startswith('0'))
    prompt = key(t['text prompt'])
    if not prompt:
        counts['missing_prompt']+=1
        continue
    y=[t[k] for k in fields[2:]]
    if not all(isinstance(v,int) and 1<=v<=4 for v in y):
        counts['invalid']+=1
        continue
    if prompt in groups:
        counts['duplicate_prompt']+=1
    if prompt not in groups or ident < groups[prompt][0]:
        groups[prompt]=(ident,*y)
rows=sorted(groups.values())
counts['kept']=len(rows)
assert len(rows)>500
assert len(rows)+sum(counts[k] for k in ['missing_prompt','invalid','duplicate_prompt'])==680
with open('input/ratings.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','visual','dynamic','alignment','factual','y'])
    w.writerows(rows)
counts['input_sha256']=digest
counts['derived_sha256']=hashlib.sha256(Path('input/ratings.csv').read_bytes()).hexdigest()
Path('results/data.json').write_text(json.dumps(dict(counts),indent=2)+'\n')
print('PROVENANCE',dict(counts))
with open('results/flow.tex','w') as f:
    for k,n in zip(['kept','missing_prompt','duplicate_prompt','invalid','leading_zero','nonnumeric'],
                   ['Nkeep','Nblank','Ndup','Ninvalid','Nzero','Nletters']):
        f.write('\\newcommand{\\'+n+'}{'+str(counts[k])+'}\n')
    f.write('\\newcommand{\\Nfit}{'+str(len(rows)-400)+'}\n')
