#!/usr/bin/env Rscript
# =============================================================================
# Publication-quality model architecture diagram
# Top-to-bottom flow: inputs at top, output at bottom
# Shows information flow and where each importance metric is computed
# =============================================================================

library(ggplot2)

theme_arch <- theme_void() +
  theme(plot.margin = margin(15, 15, 15, 15))

# ---------------------------------------------------------------------------
# Layout: Y decreases downward (y=0 = top, y=16 = bottom)
# X centered at 0, range roughly -8 to 8
# ---------------------------------------------------------------------------

# Box dimensions — wider to fit text
bw <- 3.2   # half-width of standard box
bw_s <- 2.5 # half-width of smaller box
bh <- 0.7   # half-height

boxes <- data.frame(
  # Inputs (top row, y=1)
  id    = c("atg_win",     "stop_win",    "orf_feat"),
  xc    = c(-4.5,           0,             4.5),
  yc    = c(1,              1,             1),
  hw    = c(bw_s,           bw_s,          bw_s),
  hh    = c(bh,             bh,            bh),
  label = c("ATG sequence window\n(K x 10 channels x W_atg bp)",
            "Stop sequence window\n(K x 10 channels x W_stop bp)",
            "9 ORF structural features\n(K x 9)"),
  fill  = c("#c6dbef", "#c6dbef", "#fee0d2"),
  border= c("#3182bd", "#3182bd", "#de2d26"),
  stringsAsFactors = FALSE
)

boxes <- rbind(boxes, data.frame(
  # Per-ORF encoders (y=3)
  id    = c("atg_cnn",  "stop_cnn", "struct_fc"),
  xc    = c(-4.5,        0,          4.5),
  yc    = c(3,           3,          3),
  hw    = c(bw_s,        bw_s,       bw_s),
  hh    = c(bh,          bh,         bh),
  label = c("ATG CNN\n(2 conv layers + pool)",
            "Stop CNN\n(2 conv layers + pool)",
            "Linear + ReLU"),
  fill  = c("#9ecae1", "#9ecae1", "#fcbba1"),
  border= c("#3182bd", "#3182bd", "#de2d26"),
  stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Fusion (y=5)
  id = "fusion", xc = 0, yc = 5, hw = 4, hh = bh,
  label = "Concatenate + Linear + ReLU  (per-ORF fusion)",
  fill = "#dadaeb", border = "#756bb1", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # ORF embeddings (y=6.8)
  id = "orf_embs", xc = 0, yc = 6.8, hw = 3.5, hh = bh,
  label = "K ORF embeddings  (K x 64-dim)",
  fill = "#bcbddc", border = "#756bb1", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Attention aggregator (y=8.8)
  id = "attention", xc = 0, yc = 8.8, hw = 4.5, hh = 0.9,
  label = "Attention Aggregator\n(learned softmax weights over K ORFs)\ntranscript_emb = sum( w_k * ORF_k )",
  fill = "#fdd0a2", border = "#e6550d", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Transcript embedding (y=11)
  id = "tx_emb", xc = -2, yc = 11, hw = 2.5, hh = bh,
  label = "Transcript embedding\n(64-dim)",
  fill = "#c7e9c0", border = "#31a354", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # TX features (y=11, right side)
  id = "tx_feat", xc = 4.5, yc = 11, hw = 2.5, hh = bh,
  label = "8 TX structural features\n(transcript-level)",
  fill = "#fee0d2", border = "#de2d26", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Concatenate (y=12.8)
  id = "concat", xc = 1.5, yc = 12.8, hw = 4, hh = bh * 0.7,
  label = "Concatenate  (64 + 8 = 72-dim)",
  fill = "#d9d9d9", border = "#636363", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Classification head (y=14.2)
  id = "head", xc = 1.5, yc = 14.2, hw = 3.5, hh = bh,
  label = "Linear + ReLU + Dropout\n(classification head)",
  fill = "#c7e9c0", border = "#31a354", stringsAsFactors = FALSE
))

boxes <- rbind(boxes, data.frame(
  # Output (y=15.8)
  id = "output", xc = 1.5, yc = 15.8, hw = 2, hh = bh * 0.6,
  label = "NMD logit -> P(NMD)",
  fill = "#a1d99b", border = "#31a354", stringsAsFactors = FALSE
))

# Compute rect coords
boxes$xmin <- boxes$xc - boxes$hw
boxes$xmax <- boxes$xc + boxes$hw
boxes$ymin <- boxes$yc - boxes$hh
boxes$ymax <- boxes$yc + boxes$hh

# ---------------------------------------------------------------------------
# Arrows
# ---------------------------------------------------------------------------
arr <- function(x, y, xend, yend) data.frame(x=x, y=y, xend=xend, yend=yend)

arrows <- rbind(
  # Inputs -> encoders
  arr(-4.5, 1+bh, -4.5, 3-bh),
  arr(0,    1+bh,  0,   3-bh),
  arr(4.5,  1+bh,  4.5, 3-bh),
  # Encoders -> fusion
  arr(-4.5, 3+bh, -2, 5-bh),
  arr(0,    3+bh,  0, 5-bh),
  arr(4.5,  3+bh,  2, 5-bh),
  # Fusion -> ORF embeddings
  arr(0, 5+bh, 0, 6.8-bh),
  # ORF embeddings -> attention
  arr(0, 6.8+bh, 0, 8.8-0.9),
  # Attention -> transcript embedding
  arr(-1, 8.8+0.9, -2, 11-bh),
  # TX features -> concat
  arr(4.5, 11+bh, 3.5, 12.8-bh*0.7),
  # Transcript embedding -> concat
  arr(-1, 11+bh, 0, 12.8-bh*0.7),
  # Concat -> head
  arr(1.5, 12.8+bh*0.7, 1.5, 14.2-bh),
  # Head -> output
  arr(1.5, 14.2+bh, 1.5, 15.8-bh*0.6)
)

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
p <- ggplot() +
  # Boxes
  geom_rect(data = boxes,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax,
                fill = fill, color = border),
            linewidth = 0.9, alpha = 0.9) +
  scale_fill_identity() +
  scale_color_identity() +

  # Box labels
  geom_text(data = boxes,
            aes(x = xc, y = yc, label = label),
            size = 2.6, lineheight = 0.85) +

  # Arrows
  geom_segment(data = arrows,
               aes(x = x, y = y, xend = xend, yend = yend),
               arrow = arrow(length = unit(0.15, "cm"), type = "closed"),
               linewidth = 0.5, color = "grey30") +

  # ── Shared-weight bracket ──
  annotate("segment", x = -7.8, xend = -7.8, y = 0.2, yend = 5.8,
           linewidth = 1.5, color = "grey55") +
  annotate("segment", x = -7.8, xend = -7.3, y = 0.2, yend = 0.2,
           linewidth = 0.5, color = "grey55") +
  annotate("segment", x = -7.8, xend = -7.3, y = 5.8, yend = 5.8,
           linewidth = 0.5, color = "grey55") +
  annotate("text", x = -8.5, y = 3,
           label = "Shared-weight\nper-ORF encoder\n(applied to each\nof K ORFs)",
           size = 2.3, color = "grey40", fontface = "italic") +

  # ── Importance metric annotations ──

  # DeepSHAP (purple) -> sequence inputs
  annotate("label", x = -9.5, y = 1,
           label = "DeepSHAP\n(per-nucleotide\nsequence attribution)",
           size = 2.2, color = "#7570b3", fill = "white",
           label.padding = unit(0.25, "lines"), fontface = "bold") +
  annotate("segment", x = -7.5, xend = -7.1, y = 1, yend = 1,
           linewidth = 0.8, color = "#7570b3",
           arrow = arrow(length = unit(0.12, "cm"), type = "closed")) +

  # Attention weights (orange) -> aggregator
  annotate("label", x = 7.5, y = 8.8,
           label = "Attention weights\n(ORF selection\nprobability)",
           size = 2.2, color = "#e6550d", fill = "white",
           label.padding = unit(0.25, "lines"), fontface = "bold") +
  annotate("segment", x = 6, xend = 4.7, y = 8.8, yend = 8.8,
           linewidth = 0.8, color = "#e6550d",
           arrow = arrow(length = unit(0.12, "cm"), type = "closed")) +

  # Grad x input (brown) -> ORF structural features
  annotate("label", x = 9, y = 1,
           label = "Grad x input\n(ORF structural\nfeature importance)",
           size = 2.2, color = "#d95f02", fill = "white",
           label.padding = unit(0.25, "lines"), fontface = "bold") +
  annotate("segment", x = 7.8, xend = 7.1, y = 1, yend = 1,
           linewidth = 0.8, color = "#d95f02",
           arrow = arrow(length = unit(0.12, "cm"), type = "closed")) +

  # Grad x input (brown) -> TX structural features
  annotate("label", x = 9.5, y = 11,
           label = "Grad x input\n(TX structural\nfeature importance)",
           size = 2.2, color = "#d95f02", fill = "white",
           label.padding = unit(0.25, "lines"), fontface = "bold") +
  annotate("segment", x = 8.2, xend = 7.1, y = 11, yend = 11,
           linewidth = 0.8, color = "#d95f02",
           arrow = arrow(length = unit(0.12, "cm"), type = "closed")) +

  # Note about TX features bypassing attention
  annotate("text", x = 7, y = 10,
           label = "TX features bypass\nattention mechanism",
           size = 2, color = "grey50", fontface = "italic") +

  # ── Title ──
  annotate("text", x = 0.5, y = -0.8,
           label = "ORF-Centric Hybrid Model Architecture",
           size = 4.5, fontface = "bold") +
  annotate("text", x = 0.5, y = -0.2,
           label = "Information flows top to bottom. Colored annotations show where each interpretability metric is measured.",
           size = 2.5, color = "grey40") +

  coord_cartesian(xlim = c(-11.5, 11.5), ylim = c(-1.2, 16.5)) +
  theme_arch

# Save
dir.create("figures", showWarnings = FALSE)
ggsave("figures/fig0_architecture.pdf", p, width = 11, height = 12)
ggsave("figures/fig0_architecture.png", p, width = 11, height = 12, dpi = 300)
cat("Saved figures/fig0_architecture.pdf and .png\n")
