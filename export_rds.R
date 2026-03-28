#!/usr/bin/env Rscript
# =============================================================================
# 01a_export_rds.R — Export RDS files to TSV for Python consumption
#
# Inputs:  orfik_scan.rds, ref_cds_features_all.rds, paralog_genes.rds
# Outputs: results/orf_features.tsv       — per-ORF features (2.4M rows)
#          results/tx_summary.tsv         — per-transcript ORF summary (61K rows)
#          results/ref_cds_features.tsv   — structural features (61K rows)
#          results/synthetic_cds.tsv      — CDS coordinates
#          results/paralog_genes.tsv      — paralog gene list
#          results/orf_scan_metadata.json — scan parameters
#
# Note: cnn_data.tsv is already in TSV format and read directly by Python.
# =============================================================================

library(jsonlite)

cache_dir <- "/projects/talisman/shared-data/nmd/isoform_transitions/Version_6.0/isopair_wrapper/data_mashr/analysis_cache"
out_dir   <- "results"
dir.create(out_dir, showWarnings = FALSE)

# Helper: convert logical columns to 0/1 integers for clean Python consumption
logicals_to_int <- function(df) {
  bool_cols <- sapply(df, is.logical)
  if (any(bool_cols)) {
    cat("  converting logical cols to 0/1:",
        paste(names(which(bool_cols)), collapse = ", "), "\n")
    df[bool_cols] <- lapply(df[bool_cols], as.integer)
  }
  df
}

# Helper: write TSV with safe defaults (na="", quote only when needed)
safe_write_tsv <- function(df, path) {
  df <- logicals_to_int(df)
  write.table(df, file = path, sep = "\t", row.names = FALSE,
              quote = TRUE, qmethod = "double", na = "")
}

# ===========================================================================
# orfik_scan.rds
# ===========================================================================
rds_path <- file.path(cache_dir, "orfik_scan.rds")
stopifnot("orfik_scan.rds not found" = file.exists(rds_path))

cat("=== Loading orfik_scan.rds ===\n")
orfik <- readRDS(rds_path)

stopifnot("orf_features missing" = is.data.frame(orfik$orf_features))
stopifnot("tx_summary missing"   = is.data.frame(orfik$tx_summary))

cat("  orf_features:", nrow(orfik$orf_features), "rows x",
    ncol(orfik$orf_features), "cols\n")
cat("  tx_summary:  ", nrow(orfik$tx_summary), "rows x",
    ncol(orfik$tx_summary), "cols\n")

safe_write_tsv(orfik$orf_features, file.path(out_dir, "orf_features.tsv"))
cat("  -> wrote orf_features.tsv\n")

orfik$orf_features <- NULL  # free before writing next table

safe_write_tsv(orfik$tx_summary, file.path(out_dir, "tx_summary.tsv"))
cat("  -> wrote tx_summary.tsv\n")

write_json(orfik$metadata, file.path(out_dir, "orf_scan_metadata.json"),
           auto_unbox = TRUE, pretty = TRUE)
cat("  -> wrote orf_scan_metadata.json\n")

rm(orfik); gc(verbose = FALSE)

# ===========================================================================
# ref_cds_features_all.rds
# ===========================================================================
rds_path <- file.path(cache_dir, "ref_cds_features_all.rds")
stopifnot("ref_cds_features_all.rds not found" = file.exists(rds_path))

cat("\n=== Loading ref_cds_features_all.rds ===\n")
ref <- readRDS(rds_path)

stopifnot("features missing" = is.data.frame(ref$features))

cat("  features:    ", nrow(ref$features), "rows x",
    ncol(ref$features), "cols\n")

safe_write_tsv(ref$features, file.path(out_dir, "ref_cds_features.tsv"))
cat("  -> wrote ref_cds_features.tsv\n")

if (!is.null(ref$synthetic_cds) && is.data.frame(ref$synthetic_cds)) {
  safe_write_tsv(ref$synthetic_cds, file.path(out_dir, "synthetic_cds.tsv"))
  cat("  -> wrote synthetic_cds.tsv (", nrow(ref$synthetic_cds), "rows)\n")
}

rm(ref); gc(verbose = FALSE)

# ===========================================================================
# paralog_genes.rds
# ===========================================================================
rds_path <- file.path(cache_dir, "paralog_genes.rds")
stopifnot("paralog_genes.rds not found" = file.exists(rds_path))

cat("\n=== Loading paralog_genes.rds ===\n")
paralogs <- readRDS(rds_path)

cat("  class:", paste(class(paralogs), collapse = ", "), "\n")
if (is.data.frame(paralogs)) {
  cat("  dim:", nrow(paralogs), "x", ncol(paralogs), "\n")
  safe_write_tsv(paralogs, file.path(out_dir, "paralog_genes.tsv"))
  cat("  -> wrote paralog_genes.tsv\n")
} else if (is.character(paralogs)) {
  cat("  length:", length(paralogs), "gene IDs\n")
  safe_write_tsv(data.frame(gene_id = paralogs),
                 file.path(out_dir, "paralog_genes.tsv"))
  cat("  -> wrote paralog_genes.tsv\n")
} else {
  df <- data.frame(gene_id = unlist(paralogs))
  cat("  coerced to data.frame:", nrow(df), "rows\n")
  safe_write_tsv(df, file.path(out_dir, "paralog_genes.tsv"))
  cat("  -> wrote paralog_genes.tsv\n")
}

# ===========================================================================
# Verification
# ===========================================================================
cat("\n=== Verification ===\n")
exported <- list.files(out_dir, pattern = "\\.tsv$|\\.json$")
for (f in exported) {
  sz <- file.size(file.path(out_dir, f))
  cat(sprintf("  %-30s %s\n", f,
              ifelse(sz > 1e6, sprintf("%.1f MB", sz / 1e6),
                     sprintf("%.1f KB", sz / 1e3))))
}

cat("\nDone.\n")
