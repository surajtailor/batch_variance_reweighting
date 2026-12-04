import torch
import numpy as np
import pandas as pd
from loss_functions import loss_rmse, loss_nll
import matplotlib.pyplot as plt

device = torch.device("cpu")

# ===== CONFIG =====
seed_list  = [2025, 2026, 2027, 2028, 2029]
whitened   = True
epochs = 30000

hid = 64
layer = 5
act = "relu"
init = "kaiming"
folder = "results"

exp_names = ["var_rw_eps_1e1", "var_rw_eps_5e2", "var_rw_eps_1e2", "var_rw_eps_5e3", "var_rw_eps_1e3", "var_rw_eps_5e4", "var_rw_eps_1e4", "var_rw_eps_5e5", "var_rw_eps_1e5", "beta_1", "beta_0.75", "beta_0.5", "beta_0.25", "baseline"]

# Legend labels for each method (used by plot_curve)
titles = {
    "var_rw_eps_1e1": r"Ours ($\epsilon = 1\times10^{-1}$)",
    "var_rw_eps_5e2": r"Ours ($\epsilon = 5\times10^{-2}$)",
    "var_rw_eps_1e2": r"Ours ($\epsilon = 1\times10^{-2}$)",
    "var_rw_eps_5e3": r"Ours ($\epsilon = 5\times10^{-3}$)",
    "var_rw_eps_1e3": r"Ours ($\epsilon = 1\times10^{-3}$)",
    "var_rw_eps_5e4": r"Ours ($\epsilon = 5\times10^{-4}$)",
    "var_rw_eps_1e4": r"Ours ($\epsilon = 1\times10^{-4}$)",
    "var_rw_eps_5e5": r"Ours ($\epsilon = 5\times10^{-5}$)",
    "var_rw_eps_1e5": r"Ours ($\epsilon = 1\times10^{-5}$)",
    "beta_1":    r"$\beta = 1.0$",
    "beta_0.75": r"$\beta = 0.75$",
    "beta_0.5":  r"$\beta = 0.5$",
    "beta_0.25": r"$\beta = 0.25$",
    "baseline":  r"$\mathrm{Baseline}$",
}

colors = plt.cm.tab10(np.linspace(0, 1.0, len(exp_names)))
axis_fontsize  = 14
legend_fontsize = 10
linewidth      = 1.25

# ===== DATA =====
# Base signal
def base_function(x):
    return 10 * torch.sin(15 * x) + 3 * torch.sin(10 * x) + 4*torch.cos(5 * x)

# Aleatoric noise - multiple bells with different widths and positions
def aleatoric_noise_function(x, noise_std, ):
    bell1 = torch.exp(-0.5 * ((x - 3.0) / 0.6) ** 2)
    bell2 = torch.exp(-0.5 * ((x - 6.0) / 0.6) ** 2)
    bell3 = torch.exp(-0.5 * ((x - 10.0) / 0.8) ** 2)
    # Combine bells with different amplitudes
    combined = 0.7*bell1 + bell2  + 1.5*bell3
    return torch.randn_like(x) * noise_std * combined

x_test = torch.linspace(0, 15, 1000).unsqueeze(1)

# ===== COLLECTION =====
results = {exp: {"rmse": [], "nll": []} for exp in exp_names}
curves  = {exp: {"nll": [], "rmse": []} for exp in exp_names}
best = {exp: {"rmse": [], "nll": []} for exp in exp_names}

for s in seed_list:
    torch.manual_seed(s)

    # Generate synthetic data
    x_train = torch.linspace(0, 15, 5000)
    x_valid = torch.linspace(0, 15, 1000)

    # Final signal
    # Define aleatoric noise
    noise_std = 5

    # Regenerate training data to recover whitening statistics
    # Final signal
    y_train = base_function(x_train) + aleatoric_noise_function(x_train, noise_std)
    y_valid = base_function(x_valid) + aleatoric_noise_function(x_valid, noise_std)

    y_test = base_function(x_test.squeeze()) + aleatoric_noise_function(x_test.squeeze(), noise_std)

    train_data = (x_train.unsqueeze(1), y_train.unsqueeze(1))
    valid_data = (x_valid.unsqueeze(1), y_valid.unsqueeze(1))

    x_mean = x_train.mean(dim=0, keepdim=True)
    x_std  = x_train.std(dim=0, keepdim=True) + 1e-6
    y_mean = y_train.mean(dim=0, keepdim=True)
    y_std  = y_train.std(dim=0, keepdim=True) + 1e-6

    x_test_std = (x_test - x_mean) / x_std

    for exp_name in exp_names:
        model_path = f"{folder}/synthetic_IV_{exp_name}_hid_{hid}_layer_{layer}_act_{act}_init_{init}_{s}"
        best_path = f"{folder}/synthetic_IV_{exp_name}_hid_{hid}_layer_{layer}_act_{act}_init_{init}_{s}_best.csv"
        metrics_path = f"{folder}/synthetic_IV_{exp_name}_hid_{hid}_layer_{layer}_act_{act}_init_{init}_{s}_metrics.csv"
        # ----- model eval -----
        try:
            model = torch.load(model_path, map_location=device)
            model.eval()
            with torch.no_grad():
                if whitened:
                    mu, var = model(x_test_std.unsqueeze(1))
                    mu  = mu  * y_std + y_mean
                    var = var * (y_std ** 2)
                else:
                    mu, var = model(x_test)

            rmse = loss_rmse(mu, y_test)[1].item()
            nll  = loss_nll(mu, var, y_test).item()
            results[exp_name]["rmse"].append(rmse)
            results[exp_name]["nll"].append(nll)
            print(f" seed={s} {exp_name} | RMSE={rmse:.4f} NLL={nll:.4f}")
        except FileNotFoundError:
            print(f"  MISSING model: {model_path}")

        # ----- metrics curves -----
        try:
            df_m    = pd.read_csv(metrics_path)
            nll_col = df_m["valid_nll"].values.astype(float)
            rmse_col = df_m["valid_mse"].values.astype(float)
            curves[exp_name]["nll"].append(nll_col)
            curves[exp_name]["rmse"].append(rmse_col)
            print(f"  Loaded curves: seed={s} {exp_name} ({len(nll_col)} epochs)")
        except FileNotFoundError:
            print(f"  MISSING metrics: {metrics_path}")

        # ----- best metrics -----
        try:
            df_b = pd.read_csv(best_path)
            best_nll = df_b["best_valid_nll"].values[0]
            best_rmse = df_b["best_valid_rmse"].values[0]
            best[exp_name]["nll"].append(best_nll)
            best[exp_name]["rmse"].append(best_rmse)
            print(f"  Loaded best metrics: seed={s} {exp_name} | Best RMSE={best_rmse:.4f} Best NLL={best_nll:.4f}")
        except FileNotFoundError:
            print(f"  MISSING best metrics: {best_path}")

# ===== CSV =====
rows = []
for exp_name in exp_names:
    rmse_vals = np.array(results[exp_name]["rmse"])
    nll_vals  = np.array(results[exp_name]["nll"])
    if len(rmse_vals) == 0:
        continue
    rows.append({
        "experiment": exp_name,
        "n_seeds":    len(rmse_vals),
        "rmse_mean":  rmse_vals.mean(),
        "rmse_std":   rmse_vals.std(),
        "nll_mean":   nll_vals.mean(),
        "nll_std":    nll_vals.std(),
    })

df = pd.DataFrame(rows)
df.to_csv(fr"synthetic_IV__hid_{hid}_layer_{layer}_act_{act}_sweep_summary.csv", index=False)
print(f"\nSaved: synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_sweep_summary.csv")
print(df.to_string(index=False))

# ===== CSV best =====
rows = []#for noise in noise_list:
for exp_name in exp_names:
    rmse_vals = np.array(best[exp_name]["rmse"])
    nll_vals  = np.array(best[exp_name]["nll"])
    if len(rmse_vals) == 0:
        continue
    rows.append({
        "experiment": exp_name,
        "n_seeds":    len(rmse_vals),
        "rmse_mean":  rmse_vals.mean(),
        "rmse_std":   rmse_vals.std(),
        "nll_mean":   nll_vals.mean(),
        "nll_std":    nll_vals.std(),
    })

df = pd.DataFrame(rows)
df.to_csv(fr"synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_best_sweep_summary.csv", index=False)
print(f"\nSaved: synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_best_sweep_summary.csv")
print(df.to_string(index=False))

def plot_curve(metric, ylabel, filename, log_scale=False, start=0, end=None, plot_every=10):
    fig, ax = plt.subplots()
    for exp_name, color in zip(exp_names, colors):
        arrays = curves[exp_name][metric]
        if not arrays:
            continue
        min_len = min(len(a) for a in arrays)
        mat     = np.stack([a[:min_len] for a in arrays])

        # Slice epoch range
        _end   = end if end is not None else mat.shape[1]
        mat    = mat[:, start:_end]

        mean   = mat.mean(axis=0)
        std    = mat.std(axis=0)
        epochs = np.arange(start, start + mat.shape[1])

        mean   = mean[::plot_every]
        std    = std[::plot_every]
        epochs = epochs[::plot_every]

        ax.plot(epochs, mean, label=titles[exp_name], linewidth=linewidth, color=color)
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)

    ax.set_xlabel("Epoch", fontsize=axis_fontsize)
    ax.set_ylabel(ylabel, fontsize=axis_fontsize)
    if log_scale:
        ax.set_yscale("log")
        ax.grid(which="both")
    else:
        ax.grid()
    ax.legend(fontsize=legend_fontsize)
    fig.tight_layout()
    fig.savefig(filename, format="pdf")
    print(f"Saved: {filename}")
    plt.close(fig)

plot_curve("nll", "Valid NLL",       f"synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_valid_nll.pdf",       plot_every=50, start=500, end = epochs)
plot_curve("nll", "Valid NLL (log)", f"synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_valid_nll_log.pdf",    log_scale=True, plot_every=50, start = 500, end = epochs)
plot_curve("nll", "Valid NLL",       f"synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_valid_nll_trunc.pdf",  start=500, end=epochs, plot_every=50)
plot_curve( "rmse", "Valid RMSE",       f"synthetic_IV_hid_{hid}_layer_{layer}_act_{act}_valid_rmse.pdf",        plot_every=50, start = 500, end = epochs)


# ===== FINAL FITS: every model (all methods x all seeds) =====
# Loads every saved model in `folder`, plots data + predicted mean +/- 2 std in original units,
# and saves one PDF per model plus a CSV of test RMSE / NLL to figures/synthetic_IV/.
import os

fig_dir = os.path.join("figures", "synthetic_IV")
os.makedirs(fig_dir, exist_ok=True)

# Plotting parameters
title_fontsize = 12
axis_fontsize = 14
legend_fontsize = 10
other_linewidth = 1
linewidth = 1.25
scatter_size = 0.75

def method_title(name):
    if name == "baseline":
        return r"$\mathrm{Baseline}$"
    if name.startswith("beta_"):
        return rf"$\beta = {name.split('_')[1]}$"
    if name.startswith("var_rw_eps_"):
        code = name.split("_")[-1]                          # e.g. "5e3" -> 5 x 10^-3
        return rf"Our method ($\epsilon = {code[0]}\times10^{{-{code[2:]}}}$)"
    return name

fit_rows = []
for s in seed_list:
    # Regenerate this seed's data in exactly the same random order as in training
    # (train, then valid, then test), so the whitening statistics match the model.
    torch.manual_seed(s)
    x_train = torch.linspace(0, 15, 5000)
    x_valid = torch.linspace(0, 15, 1000)
    y_train = base_function(x_train) + aleatoric_noise_function(x_train, noise_std)
    y_valid = base_function(x_valid) + aleatoric_noise_function(x_valid, noise_std)
    y_test = base_function(x_test.squeeze()) + aleatoric_noise_function(x_test.squeeze(), noise_std)

    x_mean = x_train.mean(dim=0, keepdim=True)
    x_std = x_train.std(dim=0, keepdim=True) + 1e-6
    y_mean = y_train.mean(dim=0, keepdim=True)
    y_std = y_train.std(dim=0, keepdim=True) + 1e-6
    x_test_std = (x_test - x_mean) / x_std

    for exp_name in exp_names:
        model_path = f"{folder}/synthetic_IV_{exp_name}_hid_{hid}_layer_{layer}_act_{act}_init_{init}_{s}"
        if not os.path.exists(model_path):
            print(f"  MISSING model: {model_path}")
            continue
        model = torch.load(model_path, map_location=device, weights_only=False)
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
        fit_rows.append({"experiment": exp_name, "seed": s, "rmse": rmse, "nll": nll})

        x_np = x_test.detach().cpu().numpy().squeeze()
        y_np = y_test.detach().cpu().numpy().squeeze()
        mu_np = mu.detach().cpu().numpy().squeeze()
        std_np = std.detach().cpu().numpy().squeeze()

        fig, ax = plt.subplots()
        ax.scatter(x_np, y_np, s=scatter_size, alpha=0.3, color="tab:blue", label="Data")
        ax.plot(x_np, mu_np, color="tab:red", linewidth=other_linewidth, label="Predicted Mean")
        ax.fill_between(x_np, mu_np - 2 * std_np, mu_np + 2 * std_np,
                        color="tab:red", alpha=0.2, label="Predicted Uncertainty")
        ax.set_xlabel(r"$x$", fontsize=axis_fontsize)
        ax.set_ylabel(r"$y$", fontsize=axis_fontsize)
        ax.legend(fontsize=legend_fontsize)
        ax.grid()
        ax.set_title(f"{method_title(exp_name)} | RMSE: {rmse:.4f}, NLL: {nll:.4f}", fontsize=title_fontsize)
        fig.tight_layout()
        out = os.path.join(fig_dir, f"synthetic_IV_{exp_name}_seed_{s}_final.pdf")
        fig.savefig(out, format="pdf")
        plt.close(fig)
        print(f"  Saved: {out}")

if fit_rows:
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(os.path.join(fig_dir, "synthetic_IV_final_fits_per_seed.csv"), index=False)
    summary = fits.groupby("experiment")[["rmse", "nll"]].agg(["mean", "std", "count"])
    summary = summary.reindex([e for e in exp_names if e in summary.index])
    summary.to_csv(os.path.join(fig_dir, "synthetic_IV_final_fits_summary.csv"))
    print(f"\nSaved: {fig_dir}/synthetic_IV_final_fits_per_seed.csv and _summary.csv")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
else:
    print("No models found - nothing plotted.")