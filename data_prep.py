#!/usr/bin/env python3
"""
01_data_prep.py — Build HDF5 dataset for ORF-centric NMD model.

Reads exported TSVs (from 01a_export_rds.R) and cnn_data.tsv, extracts
per-ORF sequence windows at three scales (20, 100, 500 nt) with 10-channel
encoding, assembles structural features, assigns train/val/test splits,
computes normalization stats, and writes a single HDF5.

Also produces ORF coverage diagnostics to validate K=10 cutoff.

Usage:
    python 01_data_prep.py [--results-dir results]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# Constants
# =============================================================================
CACHE_DIR = Path("/projects/talisman/shared-data/nmd/isoform_transitions/"
                 "Version_6.0/isopair_wrapper/data_mashr/analysis_cache")
SQANTI_CLASS_PATH = Path("/projects/talisman/shared-data/nmd/sqanti/results/"
                         "nmd_lungcells_classification.txt")

MAX_ORFS = 10
WINDOW_SIZES = [20, 100, 500]
N_SEQ_CHANNELS = 10  # 4 nuc + junction + ATG + 3 frame-stop + ORF body
HOLDOUT_CHRS = {"chr1", "chr3", "chr5", "chr7"}
VAL_CHRS = {"chr2", "chr4"}

# Per-ORF structural features from orfik_scan
# Note: kozak_m3/kozak_p4 are nucleotide characters, not numeric.
# kozak_score already summarizes Kozak context strength numerically.
ORF_FEATURE_COLS = [
    "orf_length", "frac_position", "frac_tx_covered",
    "kozak_score", "n_upstream_atgs", "n_downstream_ejc",
    "has_downstream_ejc",
    "is_ref_cds", "is_sqanti_cds",
]

# Transcript-level structural features from ref_cds_features
TX_FEATURE_COLS = [
    "ref_downstream_ejc", "ref_log_utr3_length", "ref_atg_density",
    "ref_atg_strong_kozak", "ref_uorf_count_overlapping",
    "ref_uorf_count_outframe", "ref_utr5_orf_coverage", "ref_stop_density",
]

NUC_TO_IDX = np.zeros(256, dtype=np.int8)
NUC_TO_IDX[:] = -1
NUC_TO_IDX[ord("A")] = 0
NUC_TO_IDX[ord("C")] = 1
NUC_TO_IDX[ord("G")] = 2
NUC_TO_IDX[ord("T")] = 3

STOP_CODONS = {b"TAA", b"TAG", b"TGA"}


# =============================================================================
# Vectorized 10-channel sequence encoding
# =============================================================================
def seq_to_uint8(seq):
    """Convert sequence string to numpy uint8 array."""
    return np.frombuffer(seq.encode("ascii"), dtype=np.uint8)


def parse_junctions(junc_str):
    """Parse comma-separated 1-based junction positions to 0-based set."""
    if pd.isna(junc_str) or junc_str == "":
        return set()
    return {int(x) - 1 for x in str(junc_str).split(",")}


def encode_window_vectorized(seq_uint8, junctions_set, center, half_win,
                              atg_pos_0based, orf_start_0based, orf_end_0based):
    """
    Encode a 10-channel window around `center`.

    Channels:
      0-3: one-hot A/C/G/T
      4:   exon-exon junction
      5:   ATG start codons (all ATGs in window)
      6-8: stop codons by reading frame relative to this ORF's ATG
      9:   ORF body (1 inside ORF boundaries, 0 outside)

    Returns (10, win_size) float16 array.
    """
    win_size = 2 * half_win
    encoded = np.zeros((N_SEQ_CHANNELS, win_size), dtype=np.float16)
    seq_len = len(seq_uint8)

    start = center - half_win
    end = center + half_win

    # Determine valid range within sequence
    w_start = max(0, start)
    w_end = min(seq_len, end)
    if w_start >= w_end:
        return encoded

    # Offset into the window array
    arr_start = w_start - start
    arr_end = arr_start + (w_end - w_start)

    # Extract the subsequence
    subseq = seq_uint8[w_start:w_end]
    nuc_idx = NUC_TO_IDX[subseq]

    # Channels 0-3: one-hot nucleotides
    valid_nuc = nuc_idx >= 0
    positions = np.arange(arr_start, arr_end)
    for c in range(4):
        mask = nuc_idx == c
        if mask.any():
            encoded[c, positions[mask]] = 1.0

    # Channel 4: junctions
    for j in junctions_set:
        idx_in_win = j - start
        if 0 <= idx_in_win < win_size:
            encoded[4, idx_in_win] = 1.0

    # Channel 5: ATG positions (scan for all ATGs in window)
    for p in range(w_start, min(w_end, seq_len - 2)):
        if seq_uint8[p] == ord("A") and seq_uint8[p+1] == ord("T") and seq_uint8[p+2] == ord("G"):
            encoded[5, p - start] = 1.0

    # Channels 6-8: stop codons by reading frame relative to this ORF's ATG
    for p in range(w_start, min(w_end, seq_len - 2)):
        codon = bytes(seq_uint8[p:p+3])
        if codon in STOP_CODONS:
            frame = (p - atg_pos_0based) % 3
            encoded[6 + frame, p - start] = 1.0

    # Channel 9: ORF body
    orf_body_start = max(orf_start_0based - start, 0)
    orf_body_end = min(orf_end_0based + 1 - start, win_size)
    if orf_body_start < orf_body_end:
        encoded[9, orf_body_start:orf_body_end] = 1.0

    return encoded


def encode_transcript_orfs(args):
    """
    Encode all ORF windows for a single transcript across all window sizes.
    Designed for use with multiprocessing.

    args: (seq_str, junctions_str, atg_positions_list, stop_positions_list,
           orf_starts_list, orf_ends_list, orf_mask_list, window_sizes)

    Returns dict: {win_size: (atg_array, stop_array)} where each is (K, 10, W).
    """
    (seq_str, junc_str, atg_centers, stop_centers,
     orf_starts, orf_ends, orf_mask_arr, window_sizes) = args

    seq_uint8 = seq_to_uint8(seq_str) if seq_str else np.array([], dtype=np.uint8)
    junctions = parse_junctions(junc_str)
    K = len(orf_mask_arr)
    result = {}

    for win_size in window_sizes:
        half_win = win_size // 2
        atg_wins = np.zeros((K, N_SEQ_CHANNELS, win_size), dtype=np.float16)
        stop_wins = np.zeros((K, N_SEQ_CHANNELS, win_size), dtype=np.float16)

        for k in range(K):
            if not orf_mask_arr[k]:
                continue
            atg_pos = atg_centers[k]
            stop_pos = stop_centers[k]
            orf_s = orf_starts[k]
            orf_e = orf_ends[k]

            if atg_pos >= 0:
                atg_wins[k] = encode_window_vectorized(
                    seq_uint8, junctions, atg_pos, half_win,
                    orf_s, orf_s, orf_e)
            if stop_pos >= 0:
                stop_wins[k] = encode_window_vectorized(
                    seq_uint8, junctions, stop_pos, half_win,
                    orf_s, orf_s, orf_e)

        result[win_size] = (atg_wins, stop_wins)

    return result


# =============================================================================
# Data loading
# =============================================================================
def load_orf_features(results_dir):
    path = results_dir / "orf_features.tsv"
    print(f"Loading {path} ...")
    df = pd.read_csv(path, sep="\t", dtype={"isoform_id": str})
    print(f"  {len(df):,} ORFs across {df['isoform_id'].nunique():,} transcripts")
    return df


def load_tx_summary(results_dir):
    path = results_dir / "tx_summary.tsv"
    print(f"Loading {path} ...")
    df = pd.read_csv(path, sep="\t", dtype={"isoform_id": str})
    print(f"  {len(df):,} transcripts")
    return df


def load_ref_features(results_dir):
    path = results_dir / "ref_cds_features.tsv"
    print(f"Loading {path} ...")
    df = pd.read_csv(path, sep="\t", dtype={"isoform_id": str})
    df = df.drop_duplicates("isoform_id")
    print(f"  {len(df):,} isoforms (deduplicated), {len(df.columns)} columns")
    return df


def load_cnn_data():
    path = CACHE_DIR / "cnn_data.tsv"
    print(f"Loading {path} ...")
    df = pd.read_csv(path, sep="\t", dtype={"isoform_id": str, "chr": str,
                                             "is_nmd": int, "tx_length": int,
                                             "seq": str, "junctions": str})
    print(f"  {len(df):,} transcripts, {df['is_nmd'].sum():,} NMD-positive")
    return df


def load_paralog_genes(results_dir):
    path = results_dir / "paralog_genes.tsv"
    print(f"Loading {path} ...")
    df = pd.read_csv(path, sep="\t")
    col = df.columns[0]
    genes = set(df[col].dropna().astype(str))
    print(f"  {len(genes):,} paralog genes")
    return genes


def load_cds_atg_positions(results_dir):
    """Load reference and SQANTI CDS ATG positions (1-based, transcript-relative)."""
    # Reference CDS ATG: ref_utr5_length is 0-based → ATG at ref_utr5_length + 1
    ref = pd.read_csv(results_dir / "ref_cds_features.tsv", sep="\t",
                       dtype={"isoform_id": str},
                       usecols=["isoform_id", "ref_atg_available", "ref_utr5_length"])
    ref = ref.drop_duplicates("isoform_id")
    ref_atg = ref[(ref["ref_atg_available"] == 1) & ref["ref_utr5_length"].notna()].copy()
    ref_atg["ref_atg_tx_pos"] = (ref_atg["ref_utr5_length"] + 1).astype(int)
    ref_map = dict(zip(ref_atg["isoform_id"], ref_atg["ref_atg_tx_pos"]))
    print(f"  Reference CDS ATG positions: {len(ref_map):,} isoforms")

    # SQANTI CDS ATG: CDS_start is 1-based transcript-relative
    sqanti = pd.read_csv(SQANTI_CLASS_PATH, sep="\t", engine="python",
                          dtype={"isoform": str},
                          usecols=["isoform", "coding", "CDS_start"])
    sqanti = sqanti[sqanti["coding"] == "coding"].drop_duplicates("isoform")
    sqanti_map = dict(zip(sqanti["isoform"],
                          sqanti["CDS_start"].astype(int)))
    print(f"  SQANTI CDS ATG positions: {len(sqanti_map):,} isoforms")

    return ref_map, sqanti_map


# =============================================================================
# ORF selection and diagnostics
# =============================================================================
def select_top_orfs(orf_df, max_k=MAX_ORFS):
    print(f"\nSelecting top-{max_k} ORFs per transcript by kozak_score ...")
    orf_df = orf_df.sort_values(["isoform_id", "kozak_score"],
                                ascending=[True, False])
    orf_df["orf_rank"] = orf_df.groupby("isoform_id").cumcount()
    selected = orf_df[orf_df["orf_rank"] < max_k].copy()
    n_tx = selected["isoform_id"].nunique()
    print(f"  Kept {len(selected):,} ORFs across {n_tx:,} transcripts")
    sizes = selected.groupby("isoform_id").size()
    print(f"  ORFs per transcript: median={sizes.median():.0f}, mean={sizes.mean():.1f}")
    return selected


def orf_coverage_diagnostics(orf_df, tx_summary, max_k=MAX_ORFS):
    print(f"\n{'='*60}")
    print(f"ORF Coverage Diagnostics (K={max_k})")
    print(f"{'='*60}")

    n_orfs = tx_summary["n_orfs"]
    print(f"\nORFs per transcript:")
    print(f"  min={n_orfs.min()}, median={n_orfs.median():.0f}, "
          f"mean={n_orfs.mean():.1f}, max={n_orfs.max()}")
    pct_over_k = (n_orfs > max_k).mean() * 100
    print(f"  Transcripts with >{max_k} ORFs: {pct_over_k:.1f}%")

    diag = pd.DataFrame({
        "metric": [
            f"transcripts_with_gt_{max_k}_orfs_pct",
            "median_orfs_per_tx",
            "mean_orfs_per_tx",
            "max_orfs_per_tx",
        ],
        "value": [
            round(pct_over_k, 2),
            round(n_orfs.median(), 1),
            round(n_orfs.mean(), 1),
            int(n_orfs.max()),
        ]
    })
    return diag


# =============================================================================
# Main dataset assembly
# =============================================================================
def build_dataset(results_dir, n_workers=8):
    # Load all data
    orf_df = load_orf_features(results_dir)
    tx_summary = load_tx_summary(results_dir)
    ref_features = load_ref_features(results_dir)
    cnn_data = load_cnn_data()
    paralog_genes = load_paralog_genes(results_dir)

    # Diagnostics
    diag = orf_coverage_diagnostics(orf_df, tx_summary, MAX_ORFS)
    diag_path = results_dir / "orf_coverage_analysis.tsv"
    diag.to_csv(diag_path, sep="\t", index=False)
    print(f"\n  -> Saved diagnostics to {diag_path}")

    # Select top-K ORFs
    orf_selected = select_top_orfs(orf_df, MAX_ORFS)
    del orf_df

    # CDS indicator features
    print("\nLoading CDS ATG positions ...")
    ref_atg_map, sqanti_atg_map = load_cds_atg_positions(results_dir)
    orf_selected["is_ref_cds"] = orf_selected.apply(
        lambda r: int(r["orf_start"] == ref_atg_map.get(r["isoform_id"], -1)),
        axis=1)
    orf_selected["is_sqanti_cds"] = orf_selected.apply(
        lambda r: int(r["orf_start"] == sqanti_atg_map.get(r["isoform_id"], -1)),
        axis=1)
    n_ref = orf_selected["is_ref_cds"].sum()
    n_sqanti = orf_selected["is_sqanti_cds"].sum()
    n_tx = orf_selected["isoform_id"].nunique()
    print(f"  is_ref_cds=1: {n_ref:,} ORFs ({100*n_ref/n_tx:.1f}% of transcripts)")
    print(f"  is_sqanti_cds=1: {n_sqanti:,} ORFs ({100*n_sqanti/n_tx:.1f}% of transcripts)")

    # Master transcript list
    tx_ids = cnn_data["isoform_id"].values
    n_tx = len(tx_ids)
    tx_id_to_idx = {tid: i for i, tid in enumerate(tx_ids)}
    print(f"\nMaster transcript list: {n_tx:,} isoforms")

    # -------------------------------------------------------------------------
    # Assign splits: train / val / test / test_paralog
    # -------------------------------------------------------------------------
    print("\nAssigning splits ...")
    chr_map = dict(zip(cnn_data["isoform_id"], cnn_data["chr"]))
    gene_lookup = dict(zip(ref_features["isoform_id"], ref_features["gene_id"])) \
        if "gene_id" in ref_features.columns else {}

    splits = []
    for tid in tx_ids:
        ch = chr_map.get(tid, "")
        if ch in HOLDOUT_CHRS:
            gene = gene_lookup.get(tid, "")
            if gene in paralog_genes:
                splits.append("test_paralog")
            else:
                splits.append("test")
        elif ch in VAL_CHRS:
            splits.append("val")
        else:
            splits.append("train")

    splits = np.array(splits)
    for s in ["train", "val", "test", "test_paralog"]:
        print(f"  {s}: {(splits == s).sum():,}")

    # -------------------------------------------------------------------------
    # Per-ORF structural features (vectorized)
    # -------------------------------------------------------------------------
    print("\nAssembling per-ORF structural features ...")
    orf_feat_array = np.zeros((n_tx, MAX_ORFS, len(ORF_FEATURE_COLS)), dtype=np.float32)
    orf_mask = np.zeros((n_tx, MAX_ORFS), dtype=bool)
    atg_centers = np.full((n_tx, MAX_ORFS), -1, dtype=np.int32)
    stop_centers = np.full((n_tx, MAX_ORFS), -1, dtype=np.int32)
    orf_starts = np.full((n_tx, MAX_ORFS), -1, dtype=np.int32)
    orf_ends = np.full((n_tx, MAX_ORFS), -1, dtype=np.int32)

    orf_sel = orf_selected[orf_selected["isoform_id"].isin(tx_id_to_idx)].copy()
    orf_sel["_tx_idx"] = orf_sel["isoform_id"].map(tx_id_to_idx)
    tx_idx_arr = orf_sel["_tx_idx"].values
    rank_arr = orf_sel["orf_rank"].values

    orf_mask[tx_idx_arr, rank_arr] = True
    # orf_start/orf_end are 1-based. Store 0-based for encoding.
    orf_starts[tx_idx_arr, rank_arr] = (orf_sel["orf_start"].values - 1).astype(np.int32)
    orf_ends[tx_idx_arr, rank_arr] = (orf_sel["orf_end"].values - 1).astype(np.int32)
    # Center on middle nucleotide of codon
    atg_centers[tx_idx_arr, rank_arr] = (orf_sel["orf_start"].values - 1 + 1).astype(np.int32)
    stop_centers[tx_idx_arr, rank_arr] = (orf_sel["orf_end"].values - 1 - 1).astype(np.int32)

    for j, col in enumerate(ORF_FEATURE_COLS):
        vals = orf_sel[col].fillna(0.0).values.astype(np.float32)
        orf_feat_array[tx_idx_arr, rank_arr, j] = vals

    print(f"  Transcripts with >=1 ORF: {orf_mask.any(axis=1).sum():,}")
    del orf_sel, orf_selected

    # -------------------------------------------------------------------------
    # Transcript-level structural features (vectorized)
    # -------------------------------------------------------------------------
    print("\nAssembling transcript-level structural features ...")
    tx_feat_array = np.zeros((n_tx, len(TX_FEATURE_COLS)), dtype=np.float32)
    ref_indexed = ref_features.set_index("isoform_id")
    common_ids = [tid for tid in tx_ids if tid in ref_indexed.index]
    common_idx = [tx_id_to_idx[tid] for tid in common_ids]
    if common_ids:
        ref_aligned = ref_indexed.loc[common_ids, TX_FEATURE_COLS].fillna(0.0).values.astype(np.float32)
        tx_feat_array[common_idx] = ref_aligned
    print(f"  Matched {len(common_ids):,}/{n_tx:,} transcripts")
    del ref_features, ref_indexed

    # -------------------------------------------------------------------------
    # Compute normalization stats on training set
    # -------------------------------------------------------------------------
    print("\nComputing normalization stats on training set ...")
    train_mask_split = splits == "train"

    orf_feat_train = orf_feat_array[train_mask_split]
    orf_mask_train = orf_mask[train_mask_split]
    # Flatten valid ORFs only
    valid_orf_feats = orf_feat_train[orf_mask_train]
    orf_feat_mean = valid_orf_feats.mean(axis=0).astype(np.float32)
    orf_feat_std = valid_orf_feats.std(axis=0).astype(np.float32)
    orf_feat_std[orf_feat_std < 1e-8] = 1.0  # avoid division by zero

    tx_feat_train = tx_feat_array[train_mask_split]
    tx_feat_mean = tx_feat_train.mean(axis=0).astype(np.float32)
    tx_feat_std = tx_feat_train.std(axis=0).astype(np.float32)
    tx_feat_std[tx_feat_std < 1e-8] = 1.0

    print(f"  ORF feature means: {orf_feat_mean}")
    print(f"  TX feature means:  {tx_feat_mean}")

    # -------------------------------------------------------------------------
    # Encode sequence windows — parallel across transcripts
    # -------------------------------------------------------------------------
    print(f"\nEncoding {N_SEQ_CHANNELS}-channel windows with {n_workers} workers ...")

    # Prepare arguments for parallel encoding
    seq_series = cnn_data["seq"].values
    junc_series = cnn_data["junctions"].values

    encode_args = []
    for i in range(n_tx):
        encode_args.append((
            seq_series[i] if pd.notna(seq_series[i]) else "",
            junc_series[i] if pd.notna(junc_series[i]) else "",
            atg_centers[i].tolist(),
            stop_centers[i].tolist(),
            orf_starts[i].tolist(),
            orf_ends[i].tolist(),
            orf_mask[i].tolist(),
            WINDOW_SIZES,
        ))

    # -------------------------------------------------------------------------
    # Write HDF5 incrementally
    # -------------------------------------------------------------------------
    h5_path = results_dir / "nmd_orf_data.h5"
    print(f"\nBuilding HDF5 at {h5_path} ...")

    with h5py.File(h5_path, "w") as f:
        # Pre-create window datasets
        for win_size in WINDOW_SIZES:
            grp = f.create_group(f"w{win_size}")
            grp.create_dataset("atg_windows",
                               shape=(n_tx, MAX_ORFS, N_SEQ_CHANNELS, win_size),
                               dtype=np.float16, compression="lzf",
                               chunks=(min(256, n_tx), MAX_ORFS, N_SEQ_CHANNELS, win_size))
            grp.create_dataset("stop_windows",
                               shape=(n_tx, MAX_ORFS, N_SEQ_CHANNELS, win_size),
                               dtype=np.float16, compression="lzf",
                               chunks=(min(256, n_tx), MAX_ORFS, N_SEQ_CHANNELS, win_size))

        # Process in batches with multiprocessing
        batch_size = 1000
        n_batches = (n_tx + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(n_batches), desc="  encoding"):
            start = batch_idx * batch_size
            end = min(start + batch_size, n_tx)
            batch_args = encode_args[start:end]

            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                results = list(executor.map(encode_transcript_orfs, batch_args))

            for win_size in WINDOW_SIZES:
                atg_batch = np.stack([r[win_size][0] for r in results])
                stop_batch = np.stack([r[win_size][1] for r in results])
                f[f"w{win_size}/atg_windows"][start:end] = atg_batch
                f[f"w{win_size}/stop_windows"][start:end] = stop_batch

        for win_size in WINDOW_SIZES:
            shape = f[f"w{win_size}/atg_windows"].shape
            print(f"  w{win_size}: atg={shape}, stop={shape}")

        # Non-window data
        f.create_dataset("orf_features", data=orf_feat_array, compression="lzf")
        f.create_dataset("orf_mask", data=orf_mask, compression="lzf")
        f.create_dataset("tx_features", data=tx_feat_array, compression="lzf")
        f.create_dataset("labels", data=cnn_data["is_nmd"].values.astype(np.int8))

        str_dt = h5py.string_dtype()
        f.create_dataset("chr", data=np.array(cnn_data["chr"].values, dtype="S"), dtype=str_dt)
        f.create_dataset("isoform_id", data=np.array(tx_ids, dtype="S"), dtype=str_dt)
        f.create_dataset("split", data=np.array(splits, dtype="S"), dtype=str_dt)

        # Normalization stats
        norm_grp = f.create_group("normalization")
        norm_grp.create_dataset("orf_feat_mean", data=orf_feat_mean)
        norm_grp.create_dataset("orf_feat_std", data=orf_feat_std)
        norm_grp.create_dataset("tx_feat_mean", data=tx_feat_mean)
        norm_grp.create_dataset("tx_feat_std", data=tx_feat_std)

        # Metadata attributes
        f.attrs["orf_feature_cols"] = json.dumps(ORF_FEATURE_COLS)
        f.attrs["tx_feature_cols"] = json.dumps(TX_FEATURE_COLS)
        f.attrs["window_sizes"] = json.dumps(WINDOW_SIZES)
        f.attrs["max_orfs"] = MAX_ORFS
        f.attrs["n_seq_channels"] = N_SEQ_CHANNELS
        f.attrs["holdout_chrs"] = json.dumps(sorted(HOLDOUT_CHRS))
        f.attrs["val_chrs"] = json.dumps(sorted(VAL_CHRS))
        f.attrs["n_transcripts"] = n_tx

    file_size_mb = os.path.getsize(h5_path) / 1e6
    print(f"\n  -> {h5_path} ({file_size_mb:.0f} MB)")
    print("Done.")


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Build HDF5 dataset for NMD ORF model")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    required = ["orf_features.tsv", "tx_summary.tsv", "ref_cds_features.tsv",
                "paralog_genes.tsv"]
    for fname in required:
        p = args.results_dir / fname
        if not p.exists():
            sys.exit(f"ERROR: {p} not found. Run 01a_export_rds.R first.")
    if not (CACHE_DIR / "cnn_data.tsv").exists():
        sys.exit(f"ERROR: {CACHE_DIR / 'cnn_data.tsv'} not found.")

    build_dataset(args.results_dir, n_workers=args.workers)


if __name__ == "__main__":
    main()
