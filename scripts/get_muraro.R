# scripts/get_muraro.R — export Muraro et al. 2016 human pancreas (CEL-seq2) with author labels
# Source: Bioconductor scRNAseq::MuraroPancreasData() (ExperimentHub).
# Writes MatrixMarket counts + gene/cell tables to data/raw/muraro/source/ for
# scripts/get_muraro.py to assemble into an h5ad.
suppressPackageStartupMessages({
  library(scRNAseq)
  library(SingleCellExperiment)
  library(Matrix)
})
out <- "data/raw/muraro/source"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

sce <- MuraroPancreasData(ensembl = FALSE)
counts <- as(assay(sce, "counts"), "CsparseMatrix")
writeMM(counts, file.path(out, "matrix.mtx"))
write.csv(data.frame(gene = rownames(sce), symbol = rowData(sce)$symbol),
          file.path(out, "genes.csv"), row.names = FALSE)
cd <- as.data.frame(colData(sce))
cd$cell_id <- colnames(sce)
write.csv(cd, file.path(out, "cells.csv"), row.names = FALSE)
writeLines(c(
  paste("scRNAseq", as.character(packageVersion("scRNAseq"))),
  paste("R", R.version.string),
  paste("dim", paste(dim(sce), collapse = " x "))
), file.path(out, "export_info.txt"))
cat("exported", dim(sce), "\n")
print(table(cd$label, useNA = "ifany"))
