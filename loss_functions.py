import torch

def loss_fn(mu, var, targets, tau= 0.5, tau_adjustment = False, clamp = True):
    mu_detach = mu.detach()
    var_detach = var.detach()

    if clamp:
        var_clamped = torch.clamp(var, min=1e-8) # Clamp the variance to avoid log(0) or division by 0
        var_clamped_detached = torch.clamp(var_detach, min=1e-8, max = 1000)  # Clamp the detached variance to avoid log(0) or division by 0
    else:
        var_clamped = var
        var_clamped_detached = var_detach

    log_likelihood = -(1 / 2) * torch.log(var_clamped.squeeze()) - (1 / 2) * (mu.squeeze() - targets.squeeze()) ** 2 / (var_clamped.squeeze())

    # Adjust the log likelihood and prior by tau if specified
    if tau_adjustment == True:
        scale = (var_clamped_detached.squeeze() ** (tau))
        log_likelihood = scale * log_likelihood

    return -torch.mean(log_likelihood)

def loss_fn_var_weighting(mu, var, targets, rescale="minmax", stats="batch", clamp=True, cond=1e-6, eps=1e-8, global_minmax=None):
    var_detach = var.detach()

    if clamp:
        var_clamped = torch.clamp(var, min=1e-8)
        var_clamped_detached = torch.clamp(var_detach, min=1e-8, max=1000)
    else:
        var_clamped = var
        var_clamped_detached = var_detach

    log_likelihood = -(1 / 2) * torch.log(var_clamped.squeeze()) - (1 / 2) * (mu.squeeze() - targets.squeeze()) ** 2 / (var_clamped.squeeze())

    # Statistics for the rescaling
    if stats == "batch":
        min_var = torch.min(var_clamped_detached, dim=0).values
        max_var = torch.max(var_clamped_detached, dim=0).values
    elif stats == "global":
        min_var, max_var = global_minmax
        min_var, max_var = min_var.to(var_clamped_detached), max_var.to(var_clamped_detached)
    else:
        raise ValueError(f"Unknown stats option: {stats}")
    mean_var = torch.mean(var_clamped_detached, dim=0)
    eps_adj = eps * (max_var - min_var)

    if rescale == "minmax":
        rescale_mu = (var_clamped_detached - min_var + eps_adj) / (max_var - min_var + cond)
        var_cond = 2 * (eps_adj ** 2)
        rescale_var = (2 * (var_clamped_detached ** 2) - 2 * (min_var ** 2) + var_cond) / (2 * (max_var ** 2) - 2 * (min_var ** 2) + cond)
        if stats == "global":
            # The model changes during the epoch, so a variance can fall just outside the epoch-start [min, max]
            rescale_mu, rescale_var = torch.clamp(rescale_mu, min=0.0), torch.clamp(rescale_var, min=0.0)
    elif rescale == "raw":
        rescale_mu, rescale_var = var_clamped_detached, var_clamped_detached ** 2
    elif rescale == "max":
        rescale_mu, rescale_var = var_clamped_detached / (max_var + cond), var_clamped_detached ** 2 / (max_var ** 2 + cond)
    else:
        raise ValueError(f"Unknown rescale option: {rescale}")

    log_likelihood_mu_reweighting = (rescale_mu.squeeze()) * log_likelihood
    log_likelihood_var_reweighting = (rescale_var.squeeze()) * log_likelihood

    return -torch.mean(log_likelihood_mu_reweighting), -torch.mean(log_likelihood_var_reweighting), min_var, max_var, mean_var, [eps_adj]

def loss_mse(mu, targets):
    se = (mu - targets.squeeze()) ** 2
    return torch.mean(se)

def loss_rmse(mu, targets):
    se = (mu.squeeze() - targets.squeeze()) ** 2
    mse = torch.mean(se)
    rmse = torch.sqrt(mse)
    return mse, rmse

def loss_nll(mu, var, targets):  # ensure variance is sufficiently large
    se = (targets.squeeze() - mu.squeeze()) ** 2
    nll = 0.5 * torch.log(2 * torch.pi * var.squeeze()) + 0.5 * se / var.squeeze()
    return torch.mean(nll)

def logmeanexp(inputs, dim=0):
    input_max = inputs.max(dim=dim)[0]
    return (inputs - input_max).exp().mean(dim=dim).log() + input_max