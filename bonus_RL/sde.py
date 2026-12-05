"""Stochastic sampling step of Flow-GRPO for a rectified-flow model, with its log-probability and KL term.

Notation (midway report, "RL methods (Bonus Track)"; Flow-GRPO, Liu et al. 2025):
  t in [0, 1]      flow time = noise level. x_t = (1 - t) x_0 + t x_1, x_0 = data, x_1 ~ N(0, I).
                   DiffSynth calls this number "sigma" (scheduler.sigmas).
  v                velocity predicted by the model at (x_t, t); for exact data, v = x_1 - x_0.
  g                diffusion coefficient of the SDE at time t (written sigma_t in the report).
  dt = t_next - t  step in flow time; dt < 0 because sampling goes from t = 1 to t = 0.

The deterministic sampler is the ODE step x_next = x + v dt. Flow-GRPO replaces it by the SDE
    dx = [ v + g^2 / (2 t) * (x + (1 - t) v) ] dt + g dw,
which has the same marginal distribution of x_t at every t. One Euler-Maruyama step is a Gaussian policy
    pi(x_next | x) = N(mean, std^2 I),
    mean = x (1 + g^2 / (2 t) dt) + v (1 + g^2 (1 - t) / (2 t)) dt,      std = g sqrt(-dt).
Log-probability and KL are divided by the number of latent entries D (mean instead of sum), as in the Flow-GRPO
code; the clip range of the probability ratio is chosen for that scaling.
"""
import math
import torch


def diffusion_coeff(times, kind="wan_linear", noise_level=1.0):
    """g_j for every step j, from the list of flow times t_0 > t_1 > ... > t_{T-1} (t_T = 0 is implied).

    kind = "wan_linear": g = a t_1 t          (Flow-GRPO code for Wan2.1: sigma_min + (sigma_max - sigma_min) sigma
                                               with sigma_max = sigmas[1] and sigma_min = the terminal sigma = 0)
    kind = "paper":      g = a sqrt(t / (1 - t)), with t_1 in the denominator when t = 1   (Flow-GRPO paper; a = 0.7)
    """
    t = [float(x) for x in times]
    assert len(t) >= 2 and noise_level > 0 and all(a > b > 0 for a, b in zip(t, t[1:])), "need >= 2 decreasing times"
    if kind == "wan_linear":
        return [noise_level * t[1] * x for x in t]
    if kind == "paper":
        return [noise_level * math.sqrt(x / (1.0 - (t[1] if x >= 1.0 else x))) for x in t]
    raise ValueError(kind)


def sde_mean_std(x, v, t, t_next, g):
    """Mean (tensor) and standard deviation (float) of the Gaussian policy pi(x_next | x) for one step t -> t_next."""
    dt = t_next - t
    mean = x * (1.0 + g * g / (2.0 * t) * dt) + v * ((1.0 + g * g * (1.0 - t) / (2.0 * t)) * dt)
    return mean, g * math.sqrt(-dt)


def ode_step(x, v, t, t_next):
    return x + v * (t_next - t)


def logprob_mean(x_next, mean, std):
    """log N(x_next; mean, std^2 I) / D for each batch element (D = number of entries per element)."""
    lp = -((x_next - mean) ** 2) / (2.0 * std * std) - math.log(std) - 0.5 * math.log(2.0 * math.pi)
    return lp.flatten(1).mean(1)


def kl_mean(mean, mean_ref, std):
    """KL( N(mean, std^2 I) || N(mean_ref, std^2 I) ) / D = |mean - mean_ref|^2 / (2 std^2 D), per batch element."""
    return ((mean - mean_ref) ** 2).flatten(1).mean(1) / (2.0 * std * std)


def grpo_policy_loss(logp_new, logp_old, advantage, clip_range):
    """Clipped GRPO objective for one transition, written as a loss (to be minimized).

    ratio = exp(logp_new - logp_old); loss = max(-A ratio, -A clip(ratio, 1 - c, 1 + c))."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = -advantage * ratio
    clipped = -advantage * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    return torch.maximum(unclipped, clipped), ratio


def group_advantages(rewards, eps=1e-4, clip=5.0):
    """A_i = (r_i - mean(r)) / (std(r) + eps), clipped to [-clip, clip], over the videos with a reward.

    rewards: list with a float or None per video (None = no valid grade). std = population standard deviation.
    Returns (advantages, has_signal): advantages has None where the reward is None; has_signal is False when fewer
    than two videos have a reward or all rewards are equal (then no update is made)."""
    idx = [i for i, r in enumerate(rewards) if r is not None and math.isfinite(r)]
    adv = [None] * len(rewards)
    if len(idx) < 2:
        return adv, False
    r = torch.tensor([rewards[i] for i in idx], dtype=torch.float64)
    std = r.std(unbiased=False)
    a = ((r - r.mean()) / (std + eps)).clamp(-clip, clip).tolist()
    for i, v in zip(idx, a):
        adv[i] = v
    return adv, bool(std > 1e-8)
