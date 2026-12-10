# scripts/get_heldout.R — export the held-out datasets for the exploratory hybrid test
# He et al. 2020 human organ atlas (Blood, Bone_Marrow, Lung) and Lawlor et al. 2017 pancreas,
# from Bioconductor scRNAseq. Writes counts + gene/cell tables to data/raw/heldout/<id>/source/.
suppressPackageStartupMessages({library(scRNAseq); library(SingleCellExperiment); library(Matrix)})
export <- function(sce, id, label_col) {
  out <- file.path("data/raw/heldout", id, "source")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  writeMM(as(assay(sce, "counts"), "CsparseMatrix"), file.path(out, "matrix.mtx"))
  rd <- as.data.frame(rowData(sce))
  sym <- if ("symbol" %in% colnames(rd)) rd$symbol else rownames(sce)
  write.csv(data.frame(gene = rownames(sce), symbol = sym), file.path(out, "genes.csv"), row.names = FALSE)
  cd <- as.data.frame(colData(sce)); cd$cell_id <- colnames(sce); cd$label <- as.character(colData(sce)[[label_col]])
  write.csv(cd, file.path(out, "cells.csv"), row.names = FALSE)
  writeLines(c(paste("scRNAseq", as.character(packageVersion("scRNAseq"))), paste("R", R.version.string),
               paste("dim", paste(dim(sce), collapse = " x ")), paste("label_column", label_col)),
             file.path(out, "export_info.txt"))
  cat(id, dim(sce), "\n")
}
if (!file.exists("data/raw/heldout/he_blood/source/cells.csv")) export(HeOrganAtlasData(tissue = "Blood"), "he_blood", "Cell_type_in_each_tissue")
export(HeOrganAtlasData(tissue = "Bone_Marrow"), "he_bone_marrow", "Cell_type_in_each_tissue")
export(HeOrganAtlasData(tissue = "Lung"), "he_lung", "Cell_type_in_each_tissue")
export(LawlorPancreasData(), "lawlor", "cell type")
