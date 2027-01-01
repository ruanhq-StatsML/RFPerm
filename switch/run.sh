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
mkdir -p input/lm
rev=cf967c0a9a04383db6f7b1108d86b2962634b4ac
for file in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json; do
  curl -fsSL --retry 2 --max-time 100 "https://huggingface.co/EleutherAI/pythia-14m/resolve/$rev/$file" -o input/lm/$file
done
cat >out/sources.sha256 <<'END'
8520dcdbd838ec0d03a850a661a07a410450eafdcdd6c862d868510e82f8f1fb  input/train.parquet
e38618270bbc24d35da7b03671a6a701d20efbd4c96a6a853e0096ab85b8e4de  input/validation.parquet
f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17  input/lm/config.json
116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1  input/lm/model.safetensors
10b8c8852c1e1f70b54d9aff61728408c28971c0e97a6c5a7b2debbd1d3e9c0c  input/lm/special_tokens_map.json
870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2  input/lm/tokenizer.json
eee017c5bd133137f45907bd0a6e781e2ccd1a533734b7ed2a2f2f4446659809  input/lm/tokenizer_config.json
END
sha256sum -c out/sources.sha256
python -m pip -q install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip -q install transformers==4.49.0
python -m pip freeze >out/versions.txt
if test -f train.py; then
  python train.py
else
  python features.py
fi
