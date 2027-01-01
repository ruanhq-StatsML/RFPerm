#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get -qq update
sudo apt-get -qq install --no-install-recommends -y r-base-core r-cran-ranger r-cran-dplyr > /tmp/apt.log
export R_LIBS_USER="$PWD/.Rlib"
mkdir -p "$R_LIBS_USER"
Rscript -e 'if (!requireNamespace("Rlab",quietly=TRUE)) install.packages("Rlab",repos="https://cloud.r-project.org",dependencies=FALSE)'
if R CMD INSTALL ../R > /tmp/rfperm-install.log 2>&1; then
  echo 'Native package installed'
else
  tail -30 /tmp/rfperm-install.log
  exit 1
fi

Rscript monitor.R
cd out
sha256sum *.csv *.json *.txt *.sha256 >SHA256SUMS
