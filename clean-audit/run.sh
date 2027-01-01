#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEBIAN_FRONTEND=noninteractive
mkdir -p results input
sudo apt-get -qq update
sudo apt-get -qq install --no-install-recommends -y r-base-core r-cran-ranger r-cran-dplyr texlive-latex-base texlive-latex-recommended poppler-utils > /tmp/rfperm-apt.log
python3 -m venv .venv
.venv/bin/python -m pip -q install pyarrow==19.0.1 numpy==2.2.5
export R_LIBS_USER="$PWD/.Rlib"
mkdir -p "$R_LIBS_USER"
Rscript -e 'if (!requireNamespace("Rlab",quietly=TRUE)) install.packages("Rlab",repos="https://cloud.r-project.org",dependencies=FALSE)'
if R CMD INSTALL ../R > /tmp/rfperm-install.log 2>&1; then
  echo 'Native package installed'
else
  tail -30 /tmp/rfperm-install.log
  echo 'Native source fallback'
fi
Rscript - <<'END_R'
if (requireNamespace("RFPerm",quietly=TRUE)) {
  permTest_ <- getFromNamespace("permTest_","RFPerm")
} else source("../R/R/permTest_.R")
set.seed(2451)
o=permTest_(rep(0,4),rep(0,4),1999L)
stopifnot(all(o$d_list==0),o$d0==0)
print(c(R=R.version.string, package=as.character(requireNamespace("RFPerm",quietly=TRUE))))
END_R
rev=4557cb71595098e68790bb35253225c2fe797dcf
url="https://huggingface.co/datasets/TIGER-Lab/VideoFeedback/resolve/$rev/annotated/test-00000-of-00001.parquet"
curl -fLsS --retry 3 --max-time 90 "$url" -o input/test.parquet
echo '028fccd2aa6aa02f3938ff547d617eb23de01d8c9cb734a8bf1b79d4dc2959bb  input/test.parquet' | sha256sum -c -
.venv/bin/python -c "import pyarrow.parquet as p; a=p.read_table('input/test.parquet');print(a.column_names,a.num_rows);assert a.num_rows==680"
if test -f study.R; then
  .venv/bin/python prepare.py
  Rscript study.R
  if ! test -f note.tex; then exit 0; fi
  cp note.tex results/
  cd results
  pdflatex -interaction=nonstopmode -halt-on-error note.tex > build.log || { tail -65 build.log; exit 1; }
  pdflatex -interaction=nonstopmode -halt-on-error note.tex > build.log
  pdfinfo note.pdf | grep Pages
  pdftotext -layout note.pdf note.txt
  grep -E 'Overfull|undefined references|Undefined control' note.log || true
  cat note.txt
  mkdir -p preview
  pdftoppm -scale-to 870 -png note.pdf preview/page
  sha256sum *.csv *.tex *.json note.pdf > SHA256SUMS
  rm -f *.aux *.log *.out
fi
