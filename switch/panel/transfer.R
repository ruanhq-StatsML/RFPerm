# Run in switch/panel. Lock the cross-domain predictions before reading held-out data.
# Independent of the original gate; this is an exploratory random-forest extension.
library(ranger)
dirs=c('sites/RFPerm-sites-0','sites/RFPerm-sites-1')
readboth=function(name)do.call(rbind,lapply(dirs,function(z)read.csv(file.path(z,paste0(name,'.csv')),stringsAsFactors=FALSE)))
dir.create('report',showWarnings=FALSE)
set.seed(2451)
d=readboth("dev")
p=readboth("rfperm")
ids=c("key","step","task","checkpoint")
d=merge(d,p,by=ids)
stopifnot(nrow(d)==109*8,length(unique(d$key))==109)
d$position=d$checkpoint/d$step
d$lossdiff=d$rl_loss-d$sft_loss
d$shift_strength=-log10(d$p)
d$relative_change=d$increase/(d$reference+1e-8)
keys=sort(unique(d$key))
folds=sample(rep(1:5,length.out=length(keys)))
d$fold=folds[match(d$key,keys)]
designs=list(pooled=c("position","step"),loss=c("position","step","reference","incoming","increase","relative_change"),
             perm=c("position","step","reference","incoming","increase","relative_change","shift_strength"))
pred=list()
for(tk in c("generation","choice")){
  w=d[d$task==tk,]
  for(f in 1:5){
    tr=w[w$fold!=f,];va=w[w$fold==f,]
    stopifnot(!length(intersect(tr$key,va$key)))
    for(model in names(designs)){
      x=designs[[model]]
      score=function(y){
        if(model=='pooled')return(sapply(va$position,function(j)mean(tr[[y]][tr$position==j])))
        if(sd(tr[[y]])<1e-10)return(rep(mean(tr[[y]]),nrow(va)))
        m=ranger(x=tr[,x,drop=FALSE],y=tr[[y]],num.trees=300,mtry=3,min.node.size=15,
                 seed=2451+f,num.threads=1)
        predict(m,data=va[,x,drop=FALSE],num.threads=1)$predictions
      }
      a=score('delta');b=score('vs_freeze');cst=score('lossdiff')
      suggest=(a>.01 & b>0 & (tk!='generation' | cst<=.05))
      pred[[length(pred)+1]]=data.frame(va[,ids],model,fold=f,over_sft=a,over_freeze=b,loss_change=cst,suggest=as.integer(suggest))
    }
  }
}
pred=do.call(rbind,pred)
stopifnot(nrow(pred)==3*109*8)
write.csv(pred,"report/locked_forecasts.csv",row.names=FALSE)
# Only now load the holdout. Each site contributes one local comparison per position.
u=readboth("test")
stopifnot(nrow(u)==109*8)
gate=d[,c(ids,"flag","eligible","delta","vs_freeze","lossdiff","p")]
names(gate)[names(gate)=='delta']='dev_delta'
names(gate)[names(gate)=='vs_freeze']='dev_freeze_delta'
e=merge(u,gate,by=ids)
for(k in names(designs)){
 q=pred[pred$model==k,c(ids,"suggest")]
 names(q)[ncol(q)]=k
 e=merge(e,q,by=ids)
}
stopifnot(nrow(e)==109*8)
e$position=e$checkpoint/e$step
e$point=as.integer(e$dev_delta>.01 & e$dev_freeze_delta>0 & (e$task!='generation' | e$lossdiff<=.05))
e$alert=as.integer(e$flag)
e$always=1L
e$never=0L
write.csv(e,"report/decisions.csv",row.names=FALSE)
s=list()
for(tk in c('generation','choice')){
 z=e[e$task==tk,]
 for(rule in c('always','never','alert','point','eligible','pooled','loss','perm')){
   use=z[[rule]]==1
   gain=ifelse(use,z$rl-z$sft,0)
   held=ifelse(use,z$rl-z$freeze,0)
   s[[length(s)+1]]=data.frame(task=tk,rule,opportunities=nrow(z),switches=sum(use),
         sites=length(unique(z$key[use])),better=sum(gain>1e-7),worse=sum(gain< -1e-7),
         tie=sum(use&abs(gain)<=1e-7),conditional_pp=if(any(use))mean(gain[use])*100 else NA,
         vs_sft_pp=mean(gain)*100,vs_freeze_pp=mean(held)*100,
         gross=sum(pmax(gain,0)*z$n),displaced=sum(pmax(-gain,0)*z$n),
         net=sum(gain*z$n))
 }
}
write.csv(do.call(rbind,s),"report/rules.csv",row.names=FALSE)
print(do.call(rbind,s))
