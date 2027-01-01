# Native batch RFPerm on a frozen model. Training and held-out reference are disjoint.
suppressPackageStartupMessages(library(ranger))
suppressPackageStartupMessages(library(RFPerm))
stopifnot(as.character(packageVersion("RFPerm"))=="0.1.0")
z <- read.csv("input/ratings.csv", colClasses=c("character",rep("numeric",5)))
stopifnot(!anyNA(z),!anyDuplicated(z$id),all(nchar(z$id)==7))
id <- z$id
D <- z[,-1]
names(D)[5] <- "Y"
B <- 1999L
seeds <- 2451:2650
sizes <- c(0L,20L,50L,100L)
methods <- c("random","balanced","RFPerm","pooled","floor")
# The repository stores observed new - ref, but permuted ref* - new*.
upper <- function(ref,cur,s) {
  set.seed(s)
  a <- RFPerm::permTest_(ref,cur,B=B)
  stopifnot(length(a$d_list)==B,abs(a$d0 - (mean(cur)-mean(ref)))<1e-10)
  (1+sum(-a$d_list >= a$d0-1e-12))/(B+1)
}
stopifnot(upper(rep(0,4),rep(0,4),1)==1,upper(rep(1,4),rep(0,4),2)==1)
# Check direction, ties and unequal group lengths against the same assignment stream.
a <- c(0,0,1); b <- c(1,4,3,1)
u <- upper(a,b,2451)
set.seed(2451)
x <- c(a,b)
d <- replicate(B,{j=sample.int(length(x),length(a));mean(x[-j])-mean(x[j])})
stopifnot(u==(1+sum(d>=mean(b)-mean(a)-1e-12))/(B+1))
rf <- function(tr,te) {
  fit <- ranger(Y~., data=tr,num.trees=150,min.node.size=max(1L,round(sqrt(nrow(tr))/2)),
     mtry=2,sample.fraction=.8,replace=TRUE,num.threads=1,seed=3451)
  predict(fit,te[,1:4],num.threads=1)$predictions
}
# Run the complete public entry point as an interface check. Its raw tail convention
# is not used to route labels. Actual gates use the package permutation primitive.
set.seed(2451)
smoke <- RFPerm::permrf(D[1:300,],D[301:400,],B=1999,tr_prop=2/3)
stopifnot(is.finite(smoke),smoke>=0,smoke<=1)
cat("NATIVE_CALLS RFPerm::permrf smoke",smoke," and RFPerm::permTest_ gates\n")
writeLines(capture.output(sessionInfo()),"results/session.txt")
ledger <- gzfile("results/ledger.csv.gz","wt")
writeLines("seed,rotated,batch,sorted_row,source_row,changed,random,balanced,RFPerm,pooled,floor",ledger)
out <- list()
traces <- list()
one <- 1:100; two <- 101:200
for(s in seeds) {
  set.seed(s)
  ix <- sample.int(nrow(D))
  tr <- D[ix[-(1:400)],]
  ref <- D[ix[1:100],]
  pool <- D[ix[101:300],]
  hold <- D[ix[301:400],]
  ranktie <- runif(200)
  shuffle <- sample(one)
  rnd <- c(sample(one,20),sample(two,20))
  hat <- rf(tr,rbind(ref,pool))
  referr <- (hat[one]-ref$Y)^2
  f <- hat[-one]
  cache <- new.env(parent=emptyenv())
  evaluate <- function(y) {
    k <- paste0('v',paste(y,collapse=""))
    if(is.null(cache[[k]])){
      update <- pool
      update$Y <- y
      cache[[k]] <- mean((rf(rbind(tr,update),hold)-hold$Y)^2)
    }
    cache[[k]]
  }
  intact <- evaluate(pool$Y)
  pb <- upper(referr,(f[two]-pool$Y[two])^2,200000L+s)
  for(m in sizes){
    j <- seq_len(200)
    if(m>0){
      moved <- shuffle[seq_len(m)]
      j[moved] <- c(moved[-1],moved[1])
    }
    obs <- pool$Y[j]
    stopifnot(identical(sort(obs),sort(pool$Y)),sum(j!=seq_along(j))==m)
    loss <- (f-obs)^2
    pa <- upper(referr,loss[one],100000L+s)
    onlyA <- pa<=.025 & pb>.025
    onlyB <- pa>.025 & pb<=.025
    k <- if(onlyA) 30L else if(onlyB) 10L else 20L
    ord <- order(-loss,ranktie)
    qa <- ord[ord<=100]; qb <- ord[ord>100]
    pick <- function(n) c(head(qa,n),head(qb,40L-n))
    global <- ord[1:40]
    choices <- list(random=rnd,balanced=pick(20L),RFPerm=pick(k),pooled=global,
                    floor=pick(max(10L,min(30L,sum(global<=100)))))
    # Complete all queues before recovering any hidden mapping.
    stopifnot(all(sapply(choices,function(v) length(v)==40L&&!anyDuplicated(v))))
    moved <- j!=seq_along(j)
    changed <- obs!=pool$Y
    mask <- sapply(choices, function(sel) as.integer(seq_along(j) %in% sel))
    write.table(data.frame(s,m,rep(c("A","B"),each=100),ix[101:300],ix[100+j],as.integer(changed),mask),ledger,
                quote=FALSE,col.names=FALSE,row.names=FALSE,sep=",")
    raw <- evaluate(obs)
    for(nm in methods) {
      sel <- choices[[nm]]
      fixed <- obs
      fixed[sel] <- pool$Y[sel]
      post <- evaluate(fixed)
      stopifnot(sum(changed[sel])==sum(changed)-sum(fixed!=pool$Y))
      out[[length(out)+1L]] <- data.frame(seed=s,rotated=m,method=nm,
        pA=pa,pB=pb,allocatedA=sum(sel<=100),wrong_owner=sum(moved[sel]),
        changed=sum(changed),restored=sum(changed[sel]),clean=intact,dirty=raw,after=post)
      traces[[length(traces)+1L]] <- data.frame(seed=s,rotated=m,method=nm,
        rows=paste(ix[100+sel],collapse="|"),
        changed_rows=paste(ix[100+sel[changed[sel]]],collapse="|"))
    }
  }
  if(s%%20L==0)cat("FINISHED SEED",s,"\n")
}
close(ledger)
res <- do.call(rbind,out)
stopifnot(nrow(res)==4000,all(res$restored<=res$changed),all(res$restored<=res$wrong_owner),
  all(res$after[res$rotated==0]==res$clean[res$rotated==0]))
write.csv(res,"results/trials.csv",row.names=FALSE)
write.csv(do.call(rbind,traces),"results/queues.csv",row.names=FALSE)
summ <- gates <- paired <- list()
for(m in sizes) {
  f <- subset(res,rotated==m & method=="RFPerm")
  stopifnot(identical(f$seed,seeds))
  gates[[length(gates)+1]] <- data.frame(rotated=m,changed=mean(f$changed),
    A=sum(f$pA<=.025),B=sum(f$pB<=.025),either=sum(pmin(f$pA,f$pB)<=.025),
    Aonly=sum(f$allocatedA==30),Bonly=sum(f$allocatedA==10))
  for(nm in methods){
    v <- subset(res,rotated==m & method==nm)
    stopifnot(identical(f$seed,v$seed))
    summ[[length(summ)+1]] <- data.frame(rotated=m,method=nm,
      owner=mean(v$wrong_owner),restored=mean(v$restored),total=sum(v$restored),
      clean=mean(v$clean),dirty=mean(v$dirty),post=mean(v$after),allocA=mean(v$allocatedA))
    delta <- f$restored-v$restored
    paired[[length(paired)+1]] <- data.frame(rotated=m,against=nm,
      net=sum(delta),win=sum(delta>0),tie=sum(delta==0),loss=sum(delta<0),
      mse_gain=mean(v$after-f$after),mse_wins=sum(f$after<v$after),mse_losses=sum(f$after>v$after))
  }
}
S <- do.call(rbind,summ); G <- do.call(rbind,gates); P <- do.call(rbind,paired)
write.csv(S,"results/summary.csv",row.names=FALSE)
write.csv(G,"results/alerts.csv",row.names=FALSE)
write.csv(P,"results/paired.csv",row.names=FALSE)
print(G);print(S,digits=6);print(P,digits=6)
# Generated LaTeX with figures from the computed output only.
nfmt <- function(v,k=3)sprintf(paste0("%.",k,"f"),v)
getset <- function(m,nm)S[S$rotated==m & S$method==nm,,drop=FALSE]
tb <- function(v)paste0(paste(v,collapse=" & ")," \\\\")
lines <- character()
def <- function(k,v){lines <<- c(lines,paste0("\\newcommand{\\",k,"}{",v,"}"))}
for(i in seq_along(sizes)) {
  m <- sizes[i]; w <- c("Zero","Light","Half","Full")[i]
  tab <- S[S$rotated==m,]
  def(paste0("Row",w),tb(c(m,nfmt(G$changed[i]),nfmt(tab$restored))))
  def(paste0("Hit",w),tb(c(m,G$A[i],G$B[i],G$either[i],G$Aonly[i],G$Bonly[i])))
  def(paste0("Risk",w),tb(c(m,nfmt(tab$dirty[1],4),nfmt(tab$post,4))))
  def(paste0("Gate",w),nfmt(tab$restored[3]))
  def(paste0("D",w),nfmt(tab$restored[3]-tab$restored[2]))
}
def("Nnull",G$either[1]);def("RateNull",nfmt(G$either[1]/2,1))
def("NAfull",G$A[4]);def("Nonly",G$Aonly[4]);def("Nother",G$Bonly[4])
def("BaseFull",nfmt(getset(100,"balanced")$restored))
def("PoolFull",nfmt(getset(100,"pooled")$restored))
def("FloorFull",nfmt(getset(100,"floor")$restored))
def("OwnerFull",nfmt(getset(100,"RFPerm")$owner))
def("RandomFull",nfmt(getset(100,"random")$restored))
def("NewLabels",nfmt(G$changed[4]))
def("CleanMSE",nfmt(S$clean[1],4))
def("BeforeMSE",nfmt(getset(100,"RFPerm")$dirty,4))
def("AfterMSE",nfmt(getset(100,"RFPerm")$post,4))
def("EqualMSE",nfmt(getset(100,"balanced")$post,4))
def("FloorMSE",nfmt(getset(100,"floor")$post,4))
def("FloorDelta",nfmt(getset(100,"RFPerm")$restored-getset(100,"floor")$restored))
for(j in 1:4){
  nm <- c("balanced","random","floor","pooled")[j]
  pp <- subset(P,rotated==100 & against==nm)
  def(paste0("Pair",c("Equal","Random","Floor","Pool")[j]),tb(c(nm,pp$net,pp$win,pp$tie,pp$loss,nfmt(pp$mse_gain,5))))
}
writeLines(lines,"results/values.tex")
cat("CHECKS_OK",nrow(res),"policy rows. No changes to the source corpus.\n")
