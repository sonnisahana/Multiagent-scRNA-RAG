# scripts/singler_run.R — SingleR on cluster-mean profiles, called from Python via Rscript
# Usage: Rscript singler_run.R <test.csv> <out.csv> celldex <Function> <label.column>
#        Rscript singler_run.R <test.csv> <out.csv> matrix <ref.mtx> <ref_genes.txt> <ref_labels.txt>
# test.csv: first column gene, one column per cluster (log-normalised means).
suppressMessages({library(SingleR); library(Matrix)})
a <- commandArgs(trailingOnly = TRUE)
test <- read.csv(a[1], check.names = FALSE, row.names = 1)
test <- as.matrix(test)
if (a[3] == "celldex") {
  suppressMessages(library(celldex))
  ref <- do.call(getExportedValue("celldex", a[4]), list())
  labels <- ref[[a[5]]]
} else {
  ref <- readMM(a[4])
  rownames(ref) <- readLines(a[5])
  labels <- readLines(a[6])
  colnames(ref) <- paste0("ref", seq_len(ncol(ref)))
}
pred <- SingleR(test = test, ref = ref, labels = labels, fine.tune = TRUE, prune = TRUE)
out <- data.frame(cluster_id = rownames(pred), label = as.character(pred$labels),
                  pruned = ifelse(is.na(pred$pruned.labels), "Unassigned", as.character(pred$pruned.labels)),
                  delta_next = as.numeric(pred$delta.next))
write.csv(out, a[2], row.names = FALSE)
cat(sprintf("SingleR %s: %d clusters, %d shared genes\n", as.character(packageVersion("SingleR")),
            nrow(out), length(intersect(rownames(test), rownames(ref)))))
