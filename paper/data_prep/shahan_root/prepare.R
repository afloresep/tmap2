#!/usr/bin/env Rscript
# Download GSE152766 ground-tissue sub-atlas and dump the parts we need as CSVs.
#
# Outputs (all next to this script):
#   pca.csv        (cells x 50)   — integrated PCA embedding, float
#   umap.csv       (cells x 2)    — published UMAP, float
#   meta.csv       (cells x k)    — @meta.data, with cell barcode as row name
#   markers.csv    (cells x <=6)  — SCT log-normalized expression for SCR,
#                                    MYB36, CASP1 (short symbols + AGI codes)
#
# Then run:  python build_h5ad.py  →  ground_tissue.h5ad
#
# SeuratDisk is NOT used. It broke against SeuratObject v5 (GetAssayData(slot=)
# is defunct), so we bypass it entirely and assemble the h5ad in Python.
#
# Requirements: R >= 4.1, Seurat >= 4.0, R.utils.
#   install.packages(c("Seurat", "R.utils"))

suppressPackageStartupMessages({
  library(Seurat)
})

if (!requireNamespace("R.utils", quietly = TRUE)) {
  stop("This script requires R.utils. Install it with: install.packages('R.utils')")
}

# Resolve this script's directory across invocation modes.
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
if (length(file_arg) > 0) {
  HERE <- dirname(normalizePath(sub("^--file=", "", file_arg[1])))
} else if (!is.null(sys.frames()) && length(sys.frames()) > 0 &&
           !is.null(sys.frame(1)$ofile)) {
  HERE <- dirname(normalizePath(sys.frame(1)$ofile))
} else {
  HERE <- getwd()
}
setwd(HERE)

URL  <- "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE152766&format=file&file=GSE152766%5FGround%5FTissue%5FAtlas%2Erds%2Egz"
RDS  <- "Ground_Tissue_Atlas.rds.gz"
UNGZ <- "Ground_Tissue_Atlas.rds"

if (!file.exists(RDS) && !file.exists(UNGZ)) {
  message("Downloading ", URL, "  (~10 GB, be patient)")
  options(timeout = 3600)
  download.file(URL, RDS, mode = "wb")
}
if (!file.exists(UNGZ)) {
  message("Decompressing ", RDS)
  R.utils::gunzip(RDS, destname = UNGZ, remove = FALSE)
}

message("Reading Seurat object …")
obj <- readRDS(UNGZ)

message("Cells: ",       ncol(obj))
message("Assays: ",      paste(Assays(obj), collapse = ", "))
message("Reductions: ",  paste(Reductions(obj), collapse = ", "))

# The integrated assay is what Shahan used for PCA / UMAP.
DefaultAssay(obj) <- if ("integrated" %in% Assays(obj)) "integrated" else "SCT"

# PCA + UMAP embeddings.
pca_all <- Embeddings(obj, "pca")
n_pc    <- min(50L, ncol(pca_all))
pca     <- pca_all[, seq_len(n_pc), drop = FALSE]
umap    <- Embeddings(obj, "umap")
message("PCA dims kept: ", n_pc, "   UMAP dims: ", ncol(umap))

# Marker gene expression from the SCT data layer (log-normalized).
# Plant datasets sometimes key on AGI codes and sometimes on short symbols.
# Look each marker up under either form, then export the column under BOTH
# names so the Python example can find it by short symbol regardless.
marker_aliases <- list(
  SCR   = c("SCR",   "AT3G54220"),
  MYB36 = c("MYB36", "AT5G57620"),
  CASP1 = c("CASP1", "AT2G36100")
)
sct <- tryCatch(
  GetAssayData(obj, assay = "SCT", layer = "data"),
  error = function(e) GetAssayData(obj, assay = "SCT", slot = "data")
)
rn <- rownames(sct)
cols <- list()
for (symbol in names(marker_aliases)) {
  hit <- marker_aliases[[symbol]][marker_aliases[[symbol]] %in% rn]
  if (length(hit) == 0) next
  vec <- as.numeric(sct[hit[1], ])
  cols[[symbol]] <- vec
  # Also expose under the AGI code, if different, for users querying by code.
  agi <- marker_aliases[[symbol]][2]
  if (agi != symbol) cols[[agi]] <- vec
}
if (length(cols) == 0) {
  stop("No markers in rownames(SCT). First 10 rownames: ",
       paste(head(rn, 10), collapse = ", "))
}
marker_expr <- do.call(cbind, cols)
colnames(marker_expr) <- names(cols)
message("Marker columns exported: ", paste(colnames(marker_expr), collapse = ", "))

# Write outputs. Keep cell barcodes as row names on meta so Python can align.
write.csv(pca,         "pca.csv",     row.names = FALSE)
write.csv(umap,        "umap.csv",    row.names = FALSE)

# Drop non-atomic (list/data.frame) metadata columns — CSV can't encode them.
meta <- obj@meta.data
atomic <- vapply(meta, function(x) is.atomic(x) && !is.list(x), logical(1))
dropped <- names(meta)[!atomic]
if (length(dropped) > 0) {
  message("Dropping non-atomic meta columns: ", paste(dropped, collapse = ", "))
}
write.csv(meta[, atomic, drop = FALSE], "meta.csv", row.names = TRUE)

write.csv(marker_expr, "markers.csv", row.names = FALSE)

message("Done. Now run: python ", file.path(HERE, "build_h5ad.py"))
