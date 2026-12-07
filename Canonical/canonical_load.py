import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loss_functions import loss_rmse, loss_nll
import os

device = torch.device("cpu")
print("Using device:", device)
whitened = True

# ===== CONFIG (as in canonical_main.py) =====
seed = 2025
noise_std = 0.01
hid = 16
layer = 3
act = "tanh"
init = "kaiming"
folder = "results"
snapshot_epoch = 3000          # the early-training panel

fig_dir = os.path.join("figures", "canonical")
os.makedirs(fig_dir, exist_ok=True)

# Set plotting parameters
title_fontsize = 12
axis_fontsize = 14
legend_fontsize = 10
other_linewidth = 1
linewidth = 1.25
scatter_size = 0.75

# Base signal
def sine_function(x, noise_std=0.01):
    return 0.4 * torch.sin(2 * torch.pi * x) + torch.randn_like(x) * noise_std

# Regenerate the data in exactly the same random order as in training (train, then valid),
# so the whitening statistics match the models; the test data is drawn afterwards.
torch.manual_seed(seed)
x_train = torch.linspace(0, 12, 1000)
x_valid = torch.linspace(0, 12, 500)
y_train = sine_function(x_train, noise_std=noise_std)
y_valid = sine_function(x_valid, noise_std=noise_std)

x_test = torch.linspace(0, 12, 500)
y_test = sine_function(x_test, noise_std=noise_std)

x_test = x_test.unsqueeze(1)
y_test = y_test.unsqueeze(1)

# Compute training statistics
x_mean = x_train.mean(dim=0, keepdim=True)
x_std = x_train.std(dim=0, keepdim=True) + 1e-6
y_mean = y_train.mean(dim=0, keepdim=True)
y_std = y_train.std(dim=0, keepdim=True) + 1e-6
x_test_std = (x_test - x_mean) / x_std

def model_path(exp_name, epoch=None):
    name = f"{folder}/canonical_{exp_name}_hid_{hid}_layer_{layer}_act_{act}_init_{init}_{seed}"
    return name if epoch is None else f"{name}_epoch{epoch}"

# (file, figure name, show the predicted variance?)
# The MSE run only trains the mean network, so its variance output is untrained and not plotted.
panels = [
    (model_path("baseline", snapshot_epoch), f"baseline_{snapshot_epoch}", True),
    (model_path("baseline"),                 "baseline_final",            True),
    (model_path("mse", snapshot_epoch),      f"mse_{snapshot_epoch}",     False),
]

rows = []
for path, name, show_var in panels:
    if not os.path.exists(path):
        print(f"  MISSING model: {path}")
        continue
    model = torch.load(path, map_location=device, weights_only=False)
    model.eval()

    with torch.no_grad():
        if whitened:
            mu, var = model(x_test_std)
            mu = mu * y_std + y_mean
            var = var * (y_std ** 2)
        else:
            mu, var = model(x_test)
    std = torch.sqrt(var)

    rmse = loss_rmse(mu, y_test)[1].item()
    nll = loss_nll(mu, var, y_test).item()
    rows.append({"panel": name, "rmse": rmse, "nll": nll if show_var else np.nan})

    # Convert once
    x_np = x_test.detach().cpu().numpy().squeeze()
    y_np = y_test.detach().cpu().numpy().squeeze()
    mu_np = mu.detach().cpu().numpy().squeeze()
    std_np = std.detach().cpu().numpy().squeeze()

    # Plot
    fig, ax = plt.subplots()
    ax.scatter(x_np, y_np, s=scatter_size, alpha=0.3, color='tab:blue', label='Data')
    ax.plot(x_np, mu_np, color='tab:red', linewidth=other_linewidth, label='Predicted Mean')
    if show_var:
        ax.fill_between(x_np, mu_np - 2 * std_np, mu_np + 2 * std_np,
                        color='tab:red', alpha=0.2, label='Predicted Uncertainty')
    ax.set_xlabel(r'$x$', fontsize=axis_fontsize)
    ax.set_ylabel(r'$y$', fontsize=axis_fontsize)
    ax.legend(fontsize=legend_fontsize)
    ax.grid()
    fig.tight_layout()
    out = os.path.join(fig_dir, f"canonical_{name}.pdf")
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"  Saved: {out} | RMSE {rmse:.4f}" + (f" | NLL {nll:.4f}" if show_var else ""))

if rows:
    pd.DataFrame(rows).to_csv(os.path.join(fig_dir, "canonical_scores.csv"), index=False)
    print(f"\nSaved: {fig_dir}/canonical_scores.csv")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))