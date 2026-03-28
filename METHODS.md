# NMD ORF Model — Methods

## Feature Definitions and CDS Sources

The model uses two levels of structural features: per-ORF (9 features) and per-transcript (8 features). Understanding their provenance is critical for interpreting the results.

### CDS identity indicators

Two binary per-ORF features identify whether an ORF corresponds to a known CDS call:

- **`is_ref_cds`**: 1 if this ORF's start position matches the **reference CDS ATG**. The reference CDS is defined as the reading frame of the gene's dominant non-NMD isoform (highest DMSO CPM across cell types). This is a gene-level anchor: for each gene, we identify the most abundant non-NMD isoform and trace its ATG through the target isoform. Available for 45,008 / 61,697 isoforms (73%). Unavailable when no non-NMD isoform in the gene shares the ATG with a top-10 ORF, or when the gene has no clearly dominant non-NMD isoform.

- **`is_sqanti_cds`**: 1 if this ORF's start position matches the **SQANTI/TransDecoder2 CDS call**. SQANTI assigns CDS via TransDecoder2, which selects the longest ORF with homology support. For novel transcripts not in reference annotation, this is the only CDS call available. Available for all 61,697 coding isoforms.

For annotated (ENST) transcripts, both indicators may flag the same ORF if TD2 and the reference agree on the reading frame. For novel transcripts, `is_ref_cds` may be available if the novel isoform belongs to a gene with a dominant non-NMD isoform whose ATG can be traced, but `is_sqanti_cds` is always available.

### Transcript-level features (`ref_` prefix)

All 8 transcript-level features are derived from the **reference CDS frame** — they describe the structural context of the reference reading frame projected onto the target isoform:

| Feature | Definition |
|---------|-----------|
| `ref_downstream_ejc` | Number of exon-exon junctions downstream of the reference CDS stop codon. This is the primary PTC indicator: >0 means the reference frame produces a premature termination codon by the EJC model of NMD. |
| `ref_log_utr3_length` | Log of the 3'UTR length as defined by the reference CDS stop codon |
| `ref_atg_density` | Density of ATG codons in the 5'UTR (upstream of the reference CDS start) |
| `ref_atg_strong_kozak` | Whether the reference CDS ATG has a strong Kozak consensus |
| `ref_uorf_count_overlapping` | Number of upstream ORFs overlapping the reference CDS |
| `ref_uorf_count_outframe` | Number of out-of-frame upstream ORFs in the 5'UTR |
| `ref_utr5_orf_coverage` | Fraction of the 5'UTR covered by upstream ORFs |
| `ref_stop_density` | Density of stop codons in the vicinity of the reference CDS stop |

**Critical caveat:** For 15,302 isoforms (25%) where `ref_atg_available == 0`, all 8 TX features are NaN in the source data and are filled to 0 in the data pipeline. This includes 12,442 novel transcripts and 2,860 annotated transcripts. For these isoforms, the model must rely entirely on the per-ORF features and sequence windows. The dominant TX-level feature `ref_downstream_ejc` (importance = 0.845) is therefore uninformative for a quarter of the data, and the model's prediction for those isoforms comes from other sources.

### Per-ORF features

These are computed fresh for each of the top-10 Kozak-ranked ORFs from the orfik scan, independent of any CDS annotation:

| Feature | Definition |
|---------|-----------|
| `orf_length` | ORF length in nucleotides |
| `frac_position` | Fractional position of ORF start within the transcript (0 = 5' end) |
| `frac_tx_covered` | Fraction of transcript length covered by this ORF |
| `kozak_score` | Kozak consensus score at the ATG |
| `n_upstream_atgs` | Number of ATG codons upstream of this ORF's start |
| `n_downstream_ejc` | Number of exon-exon junctions downstream of this ORF's stop codon |
| `has_downstream_ejc` | Binary: n_downstream_ejc > 0 |
| `is_ref_cds` | Binary: this ORF matches the reference CDS ATG (see above) |
| `is_sqanti_cds` | Binary: this ORF matches the SQANTI/TD2 CDS ATG (see above) |

Note that `n_downstream_ejc` and `has_downstream_ejc` at the ORF level are computed for each candidate ORF independently. They differ from the TX-level `ref_downstream_ejc` which is specific to the reference reading frame. For the ORF that happens to be the reference CDS, the values will agree; for other ORFs, they reflect a different stop codon position.

### Relationship to the prior structural elastic net

The prior 24-feature elastic net model (AUC = 0.94) used 12 TD2 features + 12 reference-CDS features. The ORF model replaces the TD2 feature set with the per-ORF approach: instead of relying on TD2's single (often incorrect) CDS call, it evaluates all 10 candidate ORFs via shared-weight encoding and lets attention select the most informative one. The TD2 CDS identity is retained only as the binary `is_sqanti_cds` indicator. The reference-CDS features are preserved as the 8 TX-level features.

---

## Attention Analysis (`04_interpret_attention.py`)

### Data structure

The unit of observation for most attention analyses is an **ORF-within-a-transcript**. Each test-set transcript has up to 10 ORFs (top-K by Kozak score from orfik scan). Each ORF has an attention weight assigned by the model's attention aggregator (softmax-normalized across ORFs within a transcript, so weights sum to 1 per transcript).

Test set: 15,584 transcripts (chr 1, 3, 5, 7; paralog-free), yielding 155,840 ORF-level rows (including padding). Of these, 2,386 are NMD-sensitive.

### Analysis 1: Attention by ORF type

For each binary ORF indicator (`is_ref_cds`, `is_sqanti_cds`, `has_downstream_ejc`), we compute the mean, median, and SD of attention weight for ORFs where the indicator is 1 vs 0, stratified by transcript NMD class. Mann-Whitney U test (two-sided) compares attention distributions for ref_CDS=1 vs ref_CDS=0 among NMD transcripts.

### Analysis 2: Attention entropy

Per-transcript Shannon entropy (base 2) of the attention weight vector, computed over valid (non-padding) ORFs only:

```
H = -sum(w_i * log2(w_i)) for w_i > 0
```

Normalized entropy divides by log2(n_valid_orfs) for that transcript, giving a value in [0, 1]. Transcripts with 1 valid ORF get normalized entropy = 0.

The "effective number of ORFs" = 2^H provides an intuitive scale: a transcript with H = 2.0 bits has attention equivalent to a uniform distribution over ~4 ORFs.

Mann-Whitney U test compares entropy distributions between NMD and non-NMD transcripts.

### Analysis 3: Attention vs ORF feature correlations

**What the rho values represent:** For each ORF-level feature (e.g., `orf_length`, `frac_position`), we compute the Spearman rank correlation between that feature's value and the attention weight, across all valid ORF-within-transcript observations.

The unit of observation is a single ORF. For example, rho = -0.64 for `frac_position` means: across all ~23,669 valid ORFs in NMD transcripts, ORFs located earlier in the transcript (lower fractional position) tend to receive higher attention weights.

This is a cross-ORF, cross-transcript correlation — it pools all ORFs from all transcripts together. It reflects which ORF-level properties the model uses to allocate attention, but does not account for within-transcript structure (e.g., it does not distinguish "this ORF got more attention than its siblings" from "this transcript's ORFs all got moderate attention").

Correlations are computed separately for NMD, non-NMD, and all transcripts. Features with fewer than 20 valid observations are excluded.

**Features:**
- `orf_length`: ORF length in nucleotides
- `frac_position`: fractional position of the ORF start codon within the transcript (0 = 5' end, 1 = 3' end)
- `frac_tx_covered`: fraction of transcript length covered by this ORF
- `kozak_score`: Kozak consensus score at the ATG
- `n_upstream_atgs`: number of ATG codons upstream of this ORF's start
- `n_downstream_ejc`: number of exon-exon junctions downstream of this ORF's stop codon
- `has_downstream_ejc`: binary indicator for n_downstream_ejc > 0

### Analysis 4: No-PTC NMD isoform attention

Identifies NMD-sensitive test transcripts where no ORF in the top-K has a downstream exon-junction complex (`has_downstream_ejc == 0` for all ORFs). These are "no-PTC" cases — NMD isoforms the model cannot explain via the classical PTC + downstream EJC mechanism.

For these transcripts, reports: model prediction accuracy, attention distribution across ORF ranks, and a feature comparison (mean ORF features of the top-attended ORF) between no-PTC and PTC NMD isoforms.

## Structural Feature Importance (`05_interpret_structural.py`)

### Method: Gradient x input attribution

For each test-set sample, we compute the gradient of the classification logit with respect to the structural feature inputs (ORF-level and TX-level), then multiply element-wise by the input values. This gives a per-feature, per-sample attribution score indicating how much each feature contributed to the model's output for that sample.

The model is set to eval mode (deterministic BatchNorm and no dropout) with gradients enabled on the structural feature tensors. `cls_logits.sum().backward()` computes per-sample gradients in a single batch pass (valid because samples are independent through the model).

### Interpretation in normalized space

All structural features are z-score normalized by the training set statistics before entering the model. The gradient x input attributions are therefore in **normalized space**: a mean |grad x input| of 0.06 for `has_downstream_ejc` means that a one-standard-deviation perturbation of this feature, at its observed value, shifts the logit by 0.06 on average. This makes features with different original scales directly comparable.

The **sign** of mean grad x input indicates direction: positive means the feature (in normalized units) pushes toward NMD classification; negative means it pushes away.

### Stratifications

- **By class:** Mean |grad x input| computed separately for NMD, non-NMD, and all test transcripts
- **By ORF rank:** ORF feature importance broken down by rank (0-9), showing whether the model uses different features for the top-Kozak ORF vs lower-ranked ones
- **By CDS status:** ORF feature importance for ref-CDS ORFs vs non-ref-CDS ORFs among NMD transcripts, revealing whether the model treats the reference frame differently
