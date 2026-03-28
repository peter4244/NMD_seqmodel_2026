#!/usr/bin/env python3
"""
deepshap.py — DeepSHAP sequence interpretation for NMD ORF model.

Creates wrapper models isolating ATG and stop CNN branches,
runs DeepExplainer to get per-position SHAP values, saves results.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn

from model import NMDOrfModel, build_model
from utils import NMDDataset, load_config, set_seed


class BranchWrapper(nn.Module):
    """
    Wraps a single sequence branch (ATG or stop) of the ORF model.
    Fixes all other inputs at observed values, varies only the target window.

    Input: (batch, n_channels, window_size)
    Output: (batch, 1) — classification logit
    """

    def __init__(self, full_model, branch="atg",
                 fixed_atg_windows=None, fixed_stop_windows=None,
                 fixed_orf_features=None, fixed_orf_mask=None,
                 fixed_tx_features=None, orf_index=0):
        super().__init__()
        self.full_model = full_model
        self.branch = branch
        self.fixed_atg_windows = fixed_atg_windows    # (1, K, C, W)
        self.fixed_stop_windows = fixed_stop_windows  # (1, K, C, W)
        self.fixed_orf_features = fixed_orf_features
        self.fixed_orf_mask = fixed_orf_mask
        self.fixed_tx_features = fixed_tx_features
        self.orf_index = orf_index

    def forward(self, x):
        """x: (batch, n_channels, window_size) — the window being explained."""
        batch_size = x.shape[0]
        device = x.device

        # Expand fixed inputs to match batch size
        atg_win = self.fixed_atg_windows.expand(batch_size, -1, -1, -1).clone().to(device)
        stop_win = self.fixed_stop_windows.expand(batch_size, -1, -1, -1).clone().to(device)
        orf_feat = self.fixed_orf_features.expand(batch_size, -1, -1).to(device)
        mask = self.fixed_orf_mask.expand(batch_size, -1).to(device)
        tx_feat = self.fixed_tx_features.expand(batch_size, -1).to(device)

        # Replace only the target ORF's window in the correct branch
        if self.branch == "atg":
            atg_win[:, self.orf_index] = x
        else:
            stop_win[:, self.orf_index] = x

        cls_logits, _ = self.full_model(atg_win, stop_win,
                                         orf_feat, mask, tx_feat)
        return cls_logits


def run_deepshap(config_path="config.yaml", n_explain=2000, n_background=100,
                  atg_window=None, stop_window=None, seed=None, run_id=None):
    config = load_config(config_path)
    seed = seed if seed is not None else config["training"]["seed"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws_atg = atg_window or config["data"]["window_size_atg"]
    ws_stop = stop_window or config["data"]["window_size_stop"]
    tag = f"atg{ws_atg}_stop{ws_stop}"
    run_suffix = f"_run{run_id}" if run_id is not None else ""
    results_dir = Path("results")
    h5_path = config["data"]["hdf5_path"]

    # Load model
    ckpt_path = results_dir / f"best_model_{tag}.pt"
    print(f"Loading model from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_config = {**config["model"],
                    "window_size_atg": ws_atg, "window_size_stop": ws_stop}
    model = build_model(model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load data
    print("Loading test and training data ...")
    test_ds = NMDDataset(h5_path, ws_atg, ws_stop, split="test_clean")
    train_ds = NMDDataset(h5_path, ws_atg, ws_stop, split="train")

    orf_index = 0  # top-Kozak ORF

    # Subsample for tractability
    rng = np.random.RandomState(seed)
    explain_idx = rng.choice(len(test_ds), size=min(n_explain, len(test_ds)),
                             replace=False)
    bg_idx = rng.choice(len(train_ds), size=min(n_background, len(train_ds)),
                        replace=False)

    print(f"Explaining {len(explain_idx)} test samples, {len(bg_idx)} background")

    for branch in ["atg", "stop"]:
        print(f"\n{'='*40}")
        print(f"DeepSHAP for {branch.upper()} windows")
        print(f"{'='*40}")

        # Build background tensor (target ORF's window only)
        if branch == "atg":
            bg_data = np.stack([train_ds[i]["atg_windows"][orf_index].numpy()
                                for i in bg_idx])
        else:
            bg_data = np.stack([train_ds[i]["stop_windows"][orf_index].numpy()
                                for i in bg_idx])
        bg_tensor = torch.tensor(bg_data, dtype=torch.float32).to(device)

        # Explain in batches — each sample uses its own context
        all_shap = []
        all_inputs = []
        all_labels = []
        batch_size = 100

        for start in range(0, len(explain_idx), batch_size):
            end = min(start + batch_size, len(explain_idx))
            batch_idx = explain_idx[start:end]

            batch_shap = []
            for i in batch_idx:
                sample = test_ds[i]

                # Create wrapper with this sample's own context
                wrapper = BranchWrapper(
                    model, branch=branch,
                    fixed_atg_windows=sample["atg_windows"].unsqueeze(0).to(device),
                    fixed_stop_windows=sample["stop_windows"].unsqueeze(0).to(device),
                    fixed_orf_features=sample["orf_features"].unsqueeze(0).to(device),
                    fixed_orf_mask=sample["orf_mask"].unsqueeze(0).to(device),
                    fixed_tx_features=sample["tx_features"].unsqueeze(0).to(device),
                    orf_index=orf_index,
                )

                explainer = shap.DeepExplainer(wrapper, bg_tensor)

                if branch == "atg":
                    input_win = sample["atg_windows"][orf_index].unsqueeze(0).to(device)
                else:
                    input_win = sample["stop_windows"][orf_index].unsqueeze(0).to(device)

                sv = explainer.shap_values(input_win, check_additivity=False)
                if isinstance(sv, list):
                    sv = sv[0]
                if torch.is_tensor(sv):
                    sv = sv.cpu().numpy()
                batch_shap.append(sv[0])  # (C, W)

            if branch == "atg":
                inputs = np.stack([test_ds[i]["atg_windows"][orf_index].numpy()
                                   for i in batch_idx])
            else:
                inputs = np.stack([test_ds[i]["stop_windows"][orf_index].numpy()
                                   for i in batch_idx])
            labels = np.array([test_ds[i]["label"].item() for i in batch_idx])

            all_shap.append(np.stack(batch_shap))
            all_inputs.append(inputs)
            all_labels.append(labels)

            print(f"  Explained {end}/{len(explain_idx)} samples")

        shap_arr = np.concatenate(all_shap, axis=0)
        input_arr = np.concatenate(all_inputs, axis=0)
        label_arr = np.concatenate(all_labels, axis=0)

        # Save
        out_path = results_dir / f"deepshap_{branch}_{tag}{run_suffix}.npz"
        np.savez_compressed(out_path,
                            shap_values=shap_arr,
                            inputs=input_arr,
                            labels=label_arr,
                            explain_indices=explain_idx,
                            channel_names=["A", "C", "G", "T", "junction",
                                          "ATG", "stop_f0", "stop_f1", "stop_f2",
                                          "orf_body"],
                            seed=np.array(seed))
        print(f"  -> Saved {out_path} ({shap_arr.shape})")

    # Summary statistics
    print("\nComputing summary statistics ...")
    summary_rows = []
    for branch in ["atg", "stop"]:
        data = np.load(results_dir / f"deepshap_{branch}_{tag}{run_suffix}.npz")
        shap_vals = data["shap_values"]
        labels = data["labels"]
        channel_names = data["channel_names"]

        for ch_idx, ch_name in enumerate(channel_names):
            mean_abs = np.abs(shap_vals[:, ch_idx, :]).mean()
            mean_abs_nmd = np.abs(shap_vals[labels == 1, ch_idx, :]).mean() if labels.sum() > 0 else 0
            mean_abs_ctrl = np.abs(shap_vals[labels == 0, ch_idx, :]).mean() if (1-labels).sum() > 0 else 0
            summary_rows.append({
                "branch": branch,
                "channel": ch_name,
                "mean_abs_shap": mean_abs,
                "mean_abs_shap_nmd": mean_abs_nmd,
                "mean_abs_shap_ctrl": mean_abs_ctrl,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = results_dir / f"deepshap_summary_{tag}{run_suffix}.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    print(f"  -> {summary_path}")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-explain", type=int, default=2000)
    parser.add_argument("--n-background", type=int, default=100)
    parser.add_argument("--atg-window", type=int, default=None,
                        help="Override window_size_atg from config")
    parser.add_argument("--stop-window", type=int, default=None,
                        help="Override window_size_stop from config")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override random seed (default: from config)")
    parser.add_argument("--run-id", type=int, default=None,
                        help="Run identifier for replicate experiments")
    args = parser.parse_args()
    run_deepshap(args.config, args.n_explain, args.n_background,
                 args.atg_window, args.stop_window, args.seed, args.run_id)
