import torch
import matplotlib.pyplot as plt
from loss_functions import loss_rmse, loss_nll
import pickle
import os

# GPU SETUP
torch.manual_seed(2025)
device = torch.device("cpu")
print("Using device:", device)
whitened = True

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

# Generate synthetic data
x_test = torch.linspace(0, 12, 500)

# Define aleatoric noise
noise_std = 0.01
see = 2025
seed = [see]
y_test = sine_function(x_test, noise_std=noise_std)

# Squeeze data for plotting
x_test = x_test.unsqueeze(1)
y_test = y_test.unsqueeze(1)
model_list = [torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\homo_0_01_exps\results_100000\homo_baseline_hid_16_layer_3_act_tanh_noise_0.01_init_kaiming_2025_epoch3000", map_location=device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\homo_0_01_exps\results_100000\homo_baseline_hid_16_layer_3_act_tanh_noise_0.01_init_kaiming_2025", map_location=device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\homo_0_01_exps\results_100000\homo_mse_hid_16_layer_3_act_tanh_noise_0.01_init_kaiming_2025_epoch3000", map_location = device)]

titles = ["Baseline", r"$\beta = 0.25$", r"$\beta = 0.5$", r"$\beta = 0.75$", r"$\beta = 1$", r"$\epsilon = 1\times 10^{-2}$"]
exp_names = ["baseline", "beta_0.25", "beta_0.5", "beta_0.75", "beta_1", "var_rw_eps_1e2"]
title = ["baseline_3000", "baseline_100000", "mse"]

# Repeat for different initilisations do 10
for i,model in enumerate(model_list):
    x_train = torch.linspace(0, 12, 1000)
    y_train = sine_function(x_train, noise_std=noise_std)

    # Compute training statistics
    x_mean = x_train.mean(dim=0, keepdim=True)
    x_std = x_train.std(dim=0, keepdim=True) + 1e-6

    y_mean = y_train.mean(dim=0, keepdim=True)
    y_std = y_train.std(dim=0, keepdim=True) + 1e-6

    #  Apply whitening
    x_train_std = (x_train - x_mean) / x_std
    x_test_std = (x_test - x_mean) / x_std

    y_train_std = (y_train - y_mean) / y_std
    y_test_std = (y_test - y_mean) / y_std

    model = model.to(device)
    model.eval()
    with torch.no_grad():
        mu, var = model(x_test)

    if whitened:
        with torch.no_grad():
            mu, var = model(x_test_std)
        mu = mu * y_std + y_mean
        var = var * (y_std ** 2)
        std = torch.sqrt(var)
        # Unwhiten mean
    else:
        with torch.no_grad():
            mu, var = model(x_test)
        std = torch.sqrt(var)

    rmse = loss_rmse(mu, y_test)[1].item()
    nll = loss_nll(mu, var, y_test).item()

    # Convert once
    x_np = x_test.detach().cpu().numpy().squeeze()
    y_np = y_test.detach().cpu().numpy().squeeze()
    mu_np = mu.detach().cpu().numpy().squeeze()
    std_np = std.detach().cpu().numpy().squeeze()

    # Plot
    plt.figure()
    plt.scatter(x_np, y_np, s=scatter_size, alpha=0.3, color='tab:blue', label='Data')
    plt.plot(x_np, mu_np, color='tab:red', linewidth=other_linewidth, label='Predicted Mean')
    plt.fill_between(
        x_np,
        mu_np - 2 * std_np,
        mu_np + 2 * std_np,
        color='tab:red',
        alpha=0.2,
        label='Predicted Uncertainty'
    )

    plt.xlabel(r'$x$', fontsize=axis_fontsize)
    plt.ylabel(r'$y$', fontsize=axis_fontsize)
    plt.legend(fontsize=legend_fontsize)
    plt.grid()
    #plt.tight_layout()
    #plt.title(f"RMSE: {rmse:.4f}, NLL: {nll:.4f}", fontsize=title_fontsize)
    #plt.show()
    plt.savefig(f"homo_0_01_100000_{title[i]}.pdf")