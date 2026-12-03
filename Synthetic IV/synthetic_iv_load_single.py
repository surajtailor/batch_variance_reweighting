import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from loss_functions import loss_rmse, loss_nll

# GPU SETUP
torch.manual_seed(2025)
device = torch.device("cpu")
print("Using device:", device)

whitened = True
epochs = 2001
noise = 5
folder_name = f"hetero"

# Set plotting parameters
title_fontsize = 12
axis_fontsize = 14
legend_fontsize = 10
other_linewidth = 1
linewidth = 1.25
scatter_size = 0.75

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

# Generate synthetic data
x_test = torch.linspace(0, 15, 1000)

# Define aleatoric noise
noise_std = 5
y_test = base_function(x_test) + aleatoric_noise_function(x_test, noise)

# Squeeze data for plotting
x_test = x_test.unsqueeze(1)
y_test = y_test.unsqueeze(1)

seed = 2029
model_list = [torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_baseline_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location=device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_beta_0.25_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location = device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_beta_0.5_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location = device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_beta_0.75_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location = device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_beta_1_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location = device),
              torch.load(fr"C:\Users\Suraj\Documents\01_git_repositories\01_phd_projects\Gaussian_NLL_reweighting_5\hetero_exps\results\hetero_var_rw_eps_1e2_hid_64_layer_5_act_relu_init_kaiming_{seed}", map_location = device)]

exp_names = ["baseline", "beta_0.25", "beta_0.5", "beta_0.75", "beta_1", "var_rw_eps_1e2"]
titles = [ r"$\mathrm{Baseline}$", r"$\beta = 0.25$", r"$\beta = 0.5$", r"$\beta = 0.75$", r"$\beta = 1.0$", r"Our method ($\epsilon = 1\times10^{-2}$)"]

# Repeat for different initilisations do 10

for i, model in enumerate(model_list):
    x_train = torch.linspace(0, 15, 5000)
    y_train = base_function(x_train) + aleatoric_noise_function(x_train, noise_std)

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
        label='Predicted Uncertainty')

    plt.xlabel(r'$x$', fontsize=axis_fontsize)
    plt.ylabel(r'$y$', fontsize=axis_fontsize)
    plt.legend(fontsize=legend_fontsize)
    plt.grid()
    plt.title(f"RMSE: {rmse:.4f}, NLL: {nll:.4f}", fontsize=title_fontsize)
    plt.tight_layout()
    plt.savefig(f"hetero_{exp_names[i]}_seed_{seed}_final.pdf")