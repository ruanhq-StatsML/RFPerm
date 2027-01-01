# Decompose repairs and outcome changes, conditional on a fixed review budget.
# Run after study.R, reading only trial summaries. No model is selected here.
tr <- read.csv("results/trials.csv")
byarm <- function(m,n) {
  a <- tr[tr$rotated==m & tr$method==n,]
  a[order(a$seed),]
}
out <- list()
for(m in c(0,20,50,100)){
  f <- byarm(m,"RFPerm")
  b <- byarm(m,"balanced")
  stopifnot(all(f$seed==b$seed),all(f$dirty==b$dirty))
  a <- f$allocatedA==30
  z <- f$allocatedA==10
  d <- f$restored-b$restored
  h <- f$after-b$after
  stopifnot(all(d[a]>=0),all(d[z]<=0),all(d[!(a|z)]==0),
            all(abs(h[d==0])<1e-12))
  out[[length(out)+1]] <- data.frame(rotated=m,
    gross=sum(d[a]),displaced=-sum(d[z]),net=sum(d),
    reviews_shifted=10*sum(a|z), repair_share=if(sum(f$changed))sum(f$restored)/sum(f$changed) else NA,
    owner_unchanged=mean(f$wrong_owner-f$restored),
    vs_dirty_gain=mean(f$dirty-f$after),
    vs_dirty_improve=sum(f$after<f$dirty-1e-12),
    vs_dirty_harm=sum(f$after>f$dirty+1e-12),
    more=sum(d>0),more_and_better=sum(d>0 & h< -1e-12),
    more_and_worse=sum(d>0 & h>1e-12),
    more_and_same=sum(d>0 & abs(h)<=1e-12))
}
T <- do.call(rbind,out)
print(T)
write.csv(T,"results/diagnostics.csv",row.names=FALSE)
full <- byarm(100,"RFPerm")
equal <- byarm(100,"balanced")
paired <- data.frame(seed=full$seed,allocated=full$allocatedA,pA=full$pA,pB=full$pB,
                     equal_n=equal$restored,gate_n=full$restored,
                     equal_mse=equal$after,gate_mse=full$after)
delta <- paired$gate_n-paired$equal_n
diff <- paired$gate_mse-paired$equal_mse
examples <- paired[c(which(delta>0 & diff< -1e-12)[1], which(delta>0 & diff>1e-12)[1]),]
examples <- examples[!is.na(examples$seed),]
print(examples)
write.csv(examples,"results/examples.csv",row.names=FALSE)
t <- T[4,]
def <- function(k,v)cat(sprintf("\\newcommand{\\%s}{%s}\n",k,v),file="results/values.tex",append=TRUE)
def("PctRestored",sprintf("%.1f",100*t$repair_share))
def("SwitchGain",t$gross);def("SwitchCost",t$displaced)
def("SwitchNet",t$net);def("Nshift",t$reviews_shifted)
def("Better",t$more_and_better);def("Worse",t$more_and_worse)
def("Same",t$more_and_same);def("More",t$more)
def("DirtyBetter",t$vs_dirty_improve);def("DirtyWorse",t$vs_dirty_harm)
def("Unchanged",sprintf("%.3f",t$owner_unchanged))
ex <- character()
for(i in seq_len(nrow(examples))){
  r <- examples[i,]
  ex <- c(ex,sprintf("%d & %d & %d & %.4f & %.4f \\\\",r$seed,r$equal_n,r$gate_n,r$equal_mse,r$gate_mse))
}
writeLines(paste0("\\newcommand{\\ExampleRows}{",paste(ex,collapse=" "),"}"),"results/examples.tex")

# Count changes to a balanced allocation, including under an unaltered join.
moves <- aggregate(cbind(any_move=as.integer(tr$allocatedA!=20),break_even_slots=abs(tr$allocatedA-20)),
                   by=list(rotated=tr$rotated,method=tr$method),FUN=sum)
names(moves)[4] <- "total_slots_moved"
moves$mean_slots_moved <- moves$total_slots_moved/200
print(moves)
write.csv(moves,"results/moves.csv",row.names=FALSE)
def("GateMoves",subset(moves,rotated==0 & method=="RFPerm")$any_move)
def("FloorMoves",subset(moves,rotated==0 & method=="floor")$any_move)
def("FloorSlots",sprintf("%.2f",subset(moves,rotated==0 & method=="floor")$mean_slots_moved))
def("GateSlots",sprintf("%.2f",subset(moves,rotated==0 & method=="RFPerm")$mean_slots_moved))
L <- read.csv("results/ledger.csv.gz")
stopifnot(nrow(L)==160000L,all((L$sorted_row!=L$source_row) | !L$changed))
for(n in unique(tr$method)){
  idx <- tr[tr$method==n,]
  i <- matrix(L[[n]],nrow=200)
  stopifnot(all(colSums(i)==40),all(colSums(i*matrix(L$changed,nrow=200))==idx$restored),
    all(colSums(i*matrix(L$sorted_row!=L$source_row,nrow=200))==idx$wrong_owner))
}
cat('Verified all 160000 ledger entries against each policy.\n')

def("HalfPool",sprintf("%.3f",mean(byarm(50,"pooled")$restored)))
def("HalfGain",sprintf("%.3f",mean(byarm(50,"RFPerm")$restored-byarm(50,"floor")$restored)))
def("FloorLead",sprintf("%.3f",mean(byarm(100,"floor")$restored-byarm(100,"RFPerm")$restored)))
def("FullSlots",sprintf("%.2f",t$reviews_shifted/200))
def("BreakEven",sprintf("%.3f",t$net/t$reviews_shifted))
