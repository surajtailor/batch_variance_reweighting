"""
UCI experiments: one script for all datasets (replaces uci_main_small.py, uci_main_all.py
and uci_main_large.py). Each group keeps the settings its old script used.

Train / validation / test split (per dataset, 10-fold cross validation):
  - each KFold fold is held out as the TEST set and is only used once, after training;
  - VAL_FRAC of the remaining (training) fold is held out as the VALIDATION set,
    which the trainer uses for early stopping and best-epoch selection;
  - whitening statistics come from the training part only.

Outputs (same names as before, in the folder you run from):
  {dataset}_fold{k}_{method}                 model (best-validation checkpoint)
  {dataset}_fold{k}_{method}_metrics.csv     per-epoch validation curves
  {dataset}_fold{k}_{method}_best.csv        best VALIDATION scores (whitened scale)
  {dataset}_fold{k}_{method}_test.csv        TEST scores of that model, in original units  <- report these
Splits: UCI_Datasets/<dataset>/splits_10fold/ (as before: train = whole training fold,
val = held-out fold) and UCI_Datasets/<dataset>/splits_10fold_tvt/ (train / val / test).

Usage:
  python uci_main.py                       # all groups
  python uci_main.py --groups small        # bostonHousing, energy, yacht
  python uci_main.py --groups all large
  python uci_main.py --datasets yacht --epochs 50     # quick check
"""
import argparse
import dataclasses
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from training_functions import trainer, TrainingConfig, EarlyStoppingConfig, ExperimentConfig, LossConfig, HyperConfig
from models import MVENetwork, ArchitectureConfig

# GPU SETUP (IMPORTANT)
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")
print("Using device:", device)
torch.backends.cudnn.benchmark = True
whitened = True

VAL_FRAC = 0.2          # fraction of each training fold used for validation (early stopping)
SPLIT_SEED = 2025       # KFold seed (same as before) and seed for the validation split

common_train_cfg = TrainingConfig(
    n_iter = 60000,
    learning_rate=1e-3,
    batch_size=256,
    valid_freq=1,
    scheduler_type=None,
    weight_decay=1e-3,
    num_workers=0,
    device=device,
    initialise = 'kaiming'
)

common_es_cfg = EarlyStoppingConfig(
    enabled=True,
    patience=200,
    min_delta=1e-4,
    warmup=0
)

common_arch_cfg = ArchitectureConfig(
    hidden_size=50,
    num_layers=1,
    activation_func='relu',
    shared = False,
)

hyp_cfg = HyperConfig(
    enable=False,
    initial=1e-6,
    final=1e-1,
    patience=100,
    type="schedule",
    amount=10.0,
    min_delta=1e-4,
    schedule_style="log",
    schedule_steps = 5
)

# Settings that differed between the three old scripts
GROUPS = {
    "small": dict(datasets=["bostonHousing", "energy", "yacht"],                          # uci_main_small.py
                  batch_size=64,  num_layers=1, patience=200),
    "all":   dict(datasets=["carbon", "concrete", "kin8nm", "naval", "power-plant",
                            "wine-quality-red", "wine-white"],                            # uci_main_all.py
                  batch_size=256, num_layers=1, patience=200,
                  patience_overrides={"kin8nm": 600}),
    "large": dict(datasets=["protein-tertiary-structure", "superconductivity"],           # uci_main_large.py
                  batch_size=512, num_layers=2, patience=500),
}

# Initial path name
path_name = r"UCI_Datasets"

experiments = [
    ("var_rw_eps_1e2", LossConfig(type="rw", eps=1e-2, clamp=True)),
    ("var_rw_eps_1e1", LossConfig(type="rw", eps=1e-1, clamp=True)),
    ("var_rw_eps_1e3", LossConfig(type="rw", eps=1e-3, clamp=True)),
    ("var_rw_eps_1e4", LossConfig(type="rw", eps=1e-4, clamp=True)),
    # Ablation (the full method is var_rw_eps_1e2); added last so earlier runs are unchanged
    ("abl_mu_only",      LossConfig(type="rw_mu",  eps=1e-2, clamp=True)),
    ("abl_var_only",     LossConfig(type="rw_var", eps=1e-2, clamp=True)),
    ("abl_global_stats", LossConfig(type="rw",     eps=1e-2, clamp=True, stats="global")),
    ("abl_raw_var",      LossConfig(type="rw",     eps=1e-2, clamp=True, rescale="raw")),
    ("abl_max_norm",     LossConfig(type="rw",     eps=1e-2, clamp=True, rescale="max")),
]


@torch.no_grad()
def evaluate_test(model, x_test_std, y_test, y_mean, y_std):
    """Test NLL / RMSE / MSE in the ORIGINAL units of y (averaged over points and outputs)."""
    model.eval()
    mu, var = model(x_test_std.to(device))
    mu, var = mu.cpu().reshape(y_test.shape), var.cpu().reshape(y_test.shape)
    if whitened:
        mu = mu * y_std + y_mean
        var = var * y_std ** 2
    se = (y_test - mu) ** 2
    nll = 0.5 * torch.log(2 * torch.pi * var) + 0.5 * se / var
    mse = se.mean().item()
    return {"test_nll": nll.mean().item(), "test_rmse": mse ** 0.5, "test_mse": mse}


def run_dataset(dataset, train_cfg, es_cfg, arch_cfg):
    print(f"\n===== DATASET: {dataset} =====")
    print(f"batch size {train_cfg.batch_size} | {arch_cfg.num_layers} hidden layer(s) | patience {es_cfg.patience}")
    torch.manual_seed(2025)

    data = torch.from_numpy(np.loadtxt(os.path.join(path_name, dataset, "data", "data.txt")))
    feature_index = torch.from_numpy(np.loadtxt(os.path.join(path_name, dataset, "data", "index_features.txt")))
    feature_targets = torch.from_numpy(np.loadtxt(os.path.join(path_name, dataset, "data", "index_target.txt")))

    x_data = data[:, feature_index.reshape(-1).long()].float()
    y_data = data[:, feature_targets.reshape(-1).long()].float()      # always (N, D)

    # Create a 10 fold cross validation split and train models on each split
    split_dir = os.path.join(path_name, dataset, "splits_10fold")
    tvt_dir = os.path.join(path_name, dataset, "splits_10fold_tvt")
    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(tvt_dir, exist_ok=True)

    N = x_data.shape[0]
    kf = KFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED)

    arch_cfg.input_size = x_data.shape[1]
    arch_cfg.output_size = y_data.shape[1]

    for fold, (train_full_idx, test_idx) in enumerate(kf.split(range(N))):
        train_full_idx = np.array(train_full_idx)
        test_idx = np.array(test_idx)

        # Validation set carved out of the training fold (fixed per fold, so every method uses the same split)
        rng = np.random.default_rng(SPLIT_SEED + fold)
        perm = rng.permutation(train_full_idx)
        n_val = int(round(VAL_FRAC * len(perm)))
        val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

        # Save to text files
        np.savetxt(os.path.join(split_dir, f"train_idx_fold_{fold}.txt"), train_full_idx, fmt="%d")
        np.savetxt(os.path.join(split_dir, f"val_idx_fold_{fold}.txt"), test_idx, fmt="%d")
        np.savetxt(os.path.join(tvt_dir, f"train_idx_fold_{fold}.txt"), train_idx, fmt="%d")
        np.savetxt(os.path.join(tvt_dir, f"val_idx_fold_{fold}.txt"), val_idx, fmt="%d")
        np.savetxt(os.path.join(tvt_dir, f"test_idx_fold_{fold}.txt"), test_idx, fmt="%d")
        print(f"Fold {fold}: {len(train_idx)} train / {len(val_idx)} valid / {len(test_idx)} test")

        x_train, y_train = x_data[train_idx], y_data[train_idx]
        x_valid, y_valid = x_data[val_idx], y_data[val_idx]
        x_test, y_test = x_data[test_idx], y_data[test_idx]

        # Compute training statistics
        x_mean = x_train.mean(dim=0, keepdim=True)
        x_std = x_train.std(dim=0, keepdim=True) + 1e-6

        y_mean = y_train.mean(dim=0, keepdim=True)
        y_std = y_train.std(dim=0, keepdim=True) + 1e-6

        #  Apply whitening
        x_train_std = (x_train - x_mean) / x_std
        x_valid_std = (x_valid - x_mean) / x_std
        x_test_std = (x_test - x_mean) / x_std

        y_train_std = (y_train - y_mean) / y_std
        y_valid_std = (y_valid - y_mean) / y_std

        if whitened:
            # Store train/valid datasets
            train_data = (x_train_std, y_train_std)
            valid_data = (x_valid_std, y_valid_std)
        else:
            train_data = (x_train, y_train)
            valid_data = (x_valid, y_valid)
            x_test_std = x_test

        for exp_name, loss_cfg in experiments:
            model_name = f"{dataset}_fold{fold}_{exp_name}"
            exp_cfg = ExperimentConfig(
                experiment_name=model_name,
                run_name=model_name,
                model_save_name=model_name
            )

            model = MVENetwork(
                input_size= arch_cfg.input_size,
                output_size= arch_cfg.output_size,
                hidden_size= arch_cfg.hidden_size,
                num_layers= arch_cfg.num_layers,
                activation_func= arch_cfg.activation_func,
                shared = arch_cfg.shared,
            ).to(device)

            print(f"Running {model_name}")
            print(f"Train size = {x_train.shape[0]} | Iter = {train_cfg.n_iter}")

            run_id = trainer(
                model,
                train_data,
                valid_data,
                exp_cfg,
                train_cfg,
                dataclasses.replace(loss_cfg),      # fresh copy per run
                es_cfg,
                hyp_cfg
            )

            # The trainer restores the best-validation weights into `model`; score it once on the test fold
            test = evaluate_test(model, x_test_std, y_test, y_mean, y_std)
            pd.DataFrame([{"n_test": len(test_idx), **test}]).to_csv(model_name + "_test.csv", index=False)
            print(f"TEST {model_name} | NLL {test['test_nll']:.4f} | RMSE {test['test_rmse']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="*", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("--datasets", nargs="*", help="only these datasets (from the chosen groups)")
    parser.add_argument("--epochs", type=int, help="override n_iter (quick check only)")
    args = parser.parse_args()

    for group in args.groups:
        g = GROUPS[group]
        train_cfg = dataclasses.replace(common_train_cfg, batch_size=g["batch_size"],
                                        n_iter=args.epochs or common_train_cfg.n_iter)
        arch_cfg = dataclasses.replace(common_arch_cfg, num_layers=g["num_layers"])
        for dataset in g["datasets"]:
            if args.datasets and dataset not in args.datasets:
                continue
            # Patience as in the paper's Table 5 (600 epochs for Kin8nm)
            patience = g.get("patience_overrides", {}).get(dataset, g["patience"])
            es_cfg = dataclasses.replace(common_es_cfg, patience=patience)
            run_dataset(dataset, train_cfg, es_cfg, arch_cfg)