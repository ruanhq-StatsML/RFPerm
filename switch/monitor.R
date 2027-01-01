# Upper tail on held-out reference and new losses from the same frozen checkpoint.
suppressPackageStartupMessages(library(RFPerm))
stopifnot(as.character(packageVersion("RFPerm"))=="0.1.0")
m=read.csv('out/monitor.csv')
pval=function(a,b,s) {
  set.seed(s)
  k=RFPerm::permTest_(a,b,B=9999L)
  stopifnot(abs(k$d0-(mean(b)-mean(a)))<1e-9)
  (1+sum(-k$d_list>=k$d0-1e-12))/10000
}
stopifnot(pval(rep(0,4),rep(0,8),1)==1)
tab=data.frame()
for(task in unique(m$task))for(ck in sort(unique(m$checkpoint))){
  u=m[m$task==task&m$checkpoint==ck,]
  a=u$loss[u$role=='reference'];b=u$loss[u$role=='incoming']
  stopifnot(length(a)==512,length(b)==128,all(is.finite(c(a,b))))
  p=pval(a,b,2451+ck)
  tab=rbind(tab,data.frame(task,checkpoint=ck,reference=mean(a),incoming=mean(b),
                           increase=mean(b)-mean(a),p,flag=p<=.05/8))
}
print(tab)
write.csv(tab,'out/rfperm.csv',row.names=FALSE)
writeLines(capture.output(sessionInfo()),'out/session.txt')
for(t in c('dev','test')){
 a=read.csv(paste0('out/',t,'.csv')); pairs=read.csv(paste0('out/',t,'_pairs.csv'))
 stopifnot(nrow(a)==8,nrow(pairs)==sum(a$n))
 for(i in 1:8){
   k=a[i,]; q=pairs[pairs$task==k$task & pairs$checkpoint==k$checkpoint,]
   d=q$rl-q$sft
   stopifnot(nrow(q)==k$n,!anyDuplicated(q$index),sum(d>1e-9)==k$plus,sum(d< -1e-9)==k$minus,
    abs(mean(d)-k$delta)<1e-6,abs(mean(q$d_nll)-k$rl_loss+k$sft_loss)<1e-6)
 }
}
cat('AUDIT PASSED\n')
