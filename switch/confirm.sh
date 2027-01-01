#!/usr/bin/env bash
# Confirmation only. No amendment to the original decision and no search for a threshold.
# Primary comparisons are the choice task at 256 and 512, each vs SFT and freezing.
# The other contrasts and the prefix task are descriptive replications.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p replica
cp run.sh train.py features.py monitor.R replica/
sed 's|R CMD INSTALL ../R|R CMD INSTALL ../../R|' verify.sh >replica/verify.sh
cd replica
python3 - <<'PY'
from pathlib import Path
p=Path("features.py")
before=p.read_text()
a="target=sum(ROLES[k] for k in roles)"
b="        if sp!='train':ROLES"
assert before.count(a)==before.count(b)==1
s=before.replace(a,a+" + (1400 if sp=='valid2' else 0)")
s=s.replace(b,"""        if sp=='valid2':
            assert len(keep)==3800
            # Prior groups have already populated seenid, seentxt and seenpair.
            flow['original_heldout_skipped']=2400
            keep=keep[2400:]
"""+b)
p.write_text(s)
PY
bash run.sh
bash verify.sh
Rscript - <<'RS'
before=read.csv("../out/dev.csv")
after=read.csv("out/dev.csv")
stopifnot(identical(before$eligible,after$eligible),max(abs(before$delta-after$delta))<1e-6)
z=read.csv("out/test_pairs.csv")
out=list()
for(ck in c(256,512)){
  w=z[z$task=="choice" & z$checkpoint==ck,]
  stopifnot(nrow(w)==1400)
  for(control in c("sft","freeze")){
    d=w$rl-w[[control]]
    stopifnot(all(d %in% -1:1))
    wins=sum(d>0);losses=sum(d<0)
    out[[length(out)+1]]=data.frame(ck,control,wins,losses,ties=sum(d==0),delta=mean(d),
      lcb=mean(d)-qnorm(1-.05/4)*sd(d)/sqrt(length(d)),
      p_zero=binom.test(wins,wins+losses,.5,alternative="greater")$p.value)
  }
}
r=do.call(rbind,out)
r$p_holm=p.adjust(r$p_zero,method="holm")
r$pass=r$lcb>ifelse(r$control=="sft",.01,0)
write.csv(r,"out/confirmation.csv",row.names=FALSE)
print(r)
RS
cd out
sha256sum *.csv *.json *.txt *.sha256 >SHA256SUMS
