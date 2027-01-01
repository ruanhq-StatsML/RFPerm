#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p input out
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
python3 -m venv .venv
source .venv/bin/activate
python -m pip -q install numpy==2.2.5 pyarrow==19.0.1
base=https://huggingface.co/datasets/openai/summarize_from_feedback/resolve
for split in train validation; do
  for rev in a4d82a1068e43c8edee69c452a7e763722bd5496 refs%2Fconvert%2Fparquet; do
    curl -sfL --retry 2 --max-time 100 "$base/$rev/comparisons/$split/0000.parquet" -o "input/$split.parquet" && break
  done
done
sha256sum input/*.parquet
python - <<'PY'
import pyarrow.parquet as pq,collections
for split in ['train','validation']:
 t=pq.read_table('input/'+split+'.parquet')
 print(t.schema)
 a=t.to_pylist()
 print(split,len(a),collections.Counter((r.get('split'),bool(r['info'].get('post'))) for r in a))
 print('IDS',collections.Counter((s,len({str(t['info'].get('id')) for t in a if t['split']==s and t['info'].get('post')})) for s in {t['split'] for t in a}))
 print('batch counts',collections.Counter(r['batch'] for r in a))
PY
mkdir -p input/lm
curl -fsSL --retry 3 'https://huggingface.co/api/models/EleutherAI/pythia-14m' -o input/model.json
rev=$(python -c "import json;print(json.load(open('input/model.json'))['sha'])")
echo "LM_REV $rev"
for file in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json; do
  curl -fsSL --retry 2 --max-time 100 "https://huggingface.co/EleutherAI/pythia-14m/resolve/$rev/$file" -o input/lm/$file
done
sha256sum input/lm/*
python -m pip -q install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip -q install transformers==4.49.0
python - <<'PY'
import torch, transformers as tr
lm=tr.AutoModelForCausalLM.from_pretrained("input/lm",use_safetensors=True,local_files_only=True)
t=tr.AutoTokenizer.from_pretrained("input/lm",local_files_only=True)
print('FORWARD',torch.__version__,lm.num_parameters(),lm(t("Summarize this public example",return_tensors='pt').input_ids).logits.shape)
PY
