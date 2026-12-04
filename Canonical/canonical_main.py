import torch
from training_functions import trainer, TrainingConfig,EarlyStoppingConfig, ExperimentConfig, LossConfig, HyperConfig
from models import MVENetwork, ArchitectureConfig
import matplotlib.pyplot as plt

# GPU SETUP (IMPORTANT)
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")
print("Using device:", device)
torch.backends.cudnn.benchmark = False
whitened = True

# Epochs
common_train_cfg = TrainingConfig(
    n_iter = 100000,
    learning_rate=1e-3,
    batch_size=64,
    valid_freq=1,
    scheduler_type=None,
    weight_decay= 1e-5,
    num_workers=0,
    device=device,
    initialise = 'kaiming',
)

common_es_cfg = EarlyStoppingConfig(
    enabled=False,
    patience=100,
    min_delta=1e-4,
    warmup=0,
    save_period = True,
    save_freq = 500
)

common_arch_cfg = ArchitectureConfig(
    input_size=1,
    output_size=1,
    hidden_size=16,
    num_layers=3,
    activation_func='tanh',
    shared = False,
)

hyp_cfg = HyperConfig(
    enable=False,
    initial=1e-6,
    final=1e-1,
    patience=100,
    type="exp_decay",
    total_steps = common_train_cfg.n_iter
)

# Base signal
def sine_function(x, noise_std=0.01):
    return  0.4* torch.sin(2 * torch.pi * x) + torch.randn_like(x) * noise_std

# Repeat for different initilisations do 10
seed = [2025]
noise_list = [0.01]
for noise in noise_list:
            for s in seed:
                torch.manual_seed(s)

                # Generate synthetic data
                x_train = torch.linspace(0, 12, 1000)
                x_valid = torch.linspace(0, 12, 500)

                # Final signal
                y_train = sine_function(x_train, noise_std=noise)
                y_valid = sine_function(x_valid, noise_std=noise)

                train_data = (x_train.unsqueeze(1), y_train.unsqueeze(1))
                valid_data = (x_valid.unsqueeze(1), y_valid.unsqueeze(1))

                # Compute training statistics
                x_mean = x_train.mean(dim=0, keepdim=True)
                x_std = x_train.std(dim=0, keepdim=True) + 1e-6

                y_mean = y_train.mean(dim=0, keepdim=True)
                y_std = y_train.std(dim=0, keepdim=True) + 1e-6

                #  Apply whitening
                x_train_std = (x_train - x_mean) / x_std
                x_valid_std = (x_valid - x_mean) / x_std

                y_train_std = (y_train - y_mean) / y_std
                y_valid_std = (y_valid - y_mean) / y_std

                if whitened:
                    # Store train/valid/test datasets
                    train_data = (x_train_std.unsqueeze(1), y_train_std.unsqueeze(1))
                    valid_data = (x_valid_std.unsqueeze(1), y_valid_std.unsqueeze(1))
                else:
                    # Store train/valid/test datasets
                    train_data = (x_train.unsqueeze(1), y_train.unsqueeze(1))
                    valid_data = (x_valid.unsqueeze(1), y_valid.unsqueeze(1))

                experiments = [
                    ("baseline", LossConfig(type="baseline", tau = 0.0, tau_adjustment = False, clamp = True)),
                    ("mse", LossConfig(type="mse")),]

                for exp_name, loss_cfg in experiments:
                    model_name = f"homo_{exp_name}_hid_{common_arch_cfg.hidden_size}_layer_{common_arch_cfg.num_layers}_act_{common_arch_cfg.activation_func}_noise_{noise}_init_{common_train_cfg.initialise}_{s}"
                    exp_cfg = ExperimentConfig(
                        experiment_name=model_name,
                        run_name=model_name,
                        model_save_name=model_name
                    )

                    model = MVENetwork(
                        input_size= common_arch_cfg.input_size,
                        output_size= common_arch_cfg.output_size,
                        hidden_size= common_arch_cfg.hidden_size,
                        num_layers= common_arch_cfg.num_layers,
                        activation_func= common_arch_cfg.activation_func,
                        shared = common_arch_cfg.shared,
                    ).to(device)

                    print(f"Running {model_name}")
                    print(f"Train size = {x_train.shape[0]} | Iter = {common_train_cfg.n_iter}")

                    run_id = trainer(
                        model,
                        train_data,
                        valid_data,
                        exp_cfg,
                        common_train_cfg,
                        loss_cfg,
                        common_es_cfg,
                        hyp_cfg
                    )