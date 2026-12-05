"""Checks of sde.py and of the reward formula and parser (CPU, a few seconds):  python tests/test_math.py

1. The SDE step keeps the marginal distribution of the flow. 1-D example with a known velocity field:
   x_0 ~ N(m, s^2) (data), x_1 ~ N(0, 1) (noise), x_t = (1 - t) x_0 + t x_1, so x_t ~ N((1 - t) m, (1 - t)^2 s^2 + t^2)
   and the exact velocity is v_t(x) = E[x_1 - x_0 | x_t = x]
       = -m + (t - (1 - t) s^2) / ((1 - t)^2 s^2 + t^2) * (x - (1 - t) m).
   Sampling from t = 1 to t = 0 must end at N(m, s^2) for the ODE and for the SDE with either diffusion coefficient.
2. logprob_mean and kl_mean against torch.distributions.
3. Gradient of the clipped objective: with advantage A > 0 a gradient step moves the policy mean toward the
   sampled x_next (and away from it for A < 0).
4. Reward formula, validation of grader answers, and advantages with missing rewards.
"""
import math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # the grpo folder
import sde, reward, vlm_reward

torch.manual_seed(0)
m, s = 2.0, 0.5


def v_exact(x, t):
    return -m + (t - (1 - t) * s * s) / ((1 - t) ** 2 * s * s + t * t) * (x - (1 - t) * m)


def run(times, kind, noise_level, n=400_000):
    x = torch.randn(n, 1, dtype=torch.float64)
    g = sde.diffusion_coeff(times, kind, noise_level) if kind != "ode" else None
    for j, t in enumerate(times):
        t_next = times[j + 1] if j + 1 < len(times) else 0.0
        v = v_exact(x, t)
        if kind == "ode":
            x = sde.ode_step(x, v, t, t_next)
        else:
            mean, std = sde.sde_mean_std(x, v, t, t_next, g[j])
            x = mean + std * torch.randn_like(x)
    return x.mean().item(), x.std().item()


print("1. marginals at t = 0; exact mean 2.000, std 0.500")
fine = [1 - i / 2000 for i in range(2000)]
for kind, a in (("ode", 0), ("paper", 0.7), ("wan_linear", 1.0)):
    mu, sd = run(fine, kind, a)
    print(f"   2000 uniform steps, {kind:10s}: mean {mu:.4f}, std {sd:.4f}")
    assert abs(mu - m) < 0.01 and abs(sd - s) < 0.01, (kind, mu, sd)
shift = 5.0
wan10 = [shift * u / (1 + (shift - 1) * u) for u in [1 - i / 10 for i in range(10)]]      # DiffSynth "Wan" schedule
for kind, a in (("ode", 0), ("paper", 0.7), ("wan_linear", 1.0)):
    mu, sd = run(wan10, kind, a)
    print(f"   10 Wan steps (shift 5), {kind:10s}: mean {mu:.4f}, std {sd:.4f}   (time-step error of 10 steps, not asserted)")

print("2. log-probability and KL")
x, mean, mean_ref, std = torch.randn(2, 3, 4, 5, 6), torch.randn(2, 3, 4, 5, 6), torch.randn(2, 3, 4, 5, 6), 0.37
lp = torch.distributions.Normal(mean, std).log_prob(x).flatten(1).mean(1)
kl = torch.distributions.kl_divergence(torch.distributions.Normal(mean, std),
                                       torch.distributions.Normal(mean_ref, std)).flatten(1).mean(1)
assert torch.allclose(sde.logprob_mean(x, mean, std), lp, atol=1e-5)
assert torch.allclose(sde.kl_mean(mean, mean_ref, std), kl, atol=1e-5)
print("   equal to torch.distributions: ok")

print("3. direction of the policy-gradient step")
for A in (1.0, -1.0):
    mu_ = torch.zeros(1, 1000, requires_grad=True)
    x_next = torch.randn(1, 1000) * 0.2
    logp_old = sde.logprob_mean(x_next, mu_, 0.2).detach()
    loss, ratio = sde.grpo_policy_loss(sde.logprob_mean(x_next, mu_, 0.2), logp_old, A, 1e-3)
    loss.sum().backward()
    step = -mu_.grad                                           # gradient descent direction
    cos = torch.nn.functional.cosine_similarity(step, x_next - mu_.detach()).item()
    print(f"   A = {A:+.0f}: ratio at the old policy {ratio.item():.6f}, cosine(step, x_next - mean) = {cos:+.3f}")
    assert abs(ratio.item() - 1) < 1e-6 and (cos > 0.99 if A > 0 else cos < -0.99)
adv, sig = sde.group_advantages([1.0, 1.0, 0.0, -1.0])
assert sig and abs(sum(adv)) < 1e-9 and abs(adv[0] - (1 - 0.25) / (math.sqrt(0.6875) + 1e-4)) < 1e-9
assert sde.group_advantages([0.5, 0.5, 0.5])[1] is False
adv, sig = sde.group_advantages([0.0, None, 1.0, None])            # videos without a grade do not enter mean and std
assert sig and adv[1] is None and adv[3] is None and abs(adv[0] + 1 / (1 + 2e-4)) < 1e-6 and abs(adv[2] - 1 / (1 + 2e-4)) < 1e-6
assert sde.group_advantages([None, 0.3, None]) == ([None, None, None], False)
print("   advantages: ok")

print("4. reward")
g = lambda c, f, sh, co, t: {"count": c, "force": f, "shape": sh, "contact": co, "task": t}
assert reward.reward_from_grades(g(0, 0, 0, 0, 1)) == 1.0          # best: task done, no violation
assert reward.reward_from_grades(g(0, 0, 0, 0, 0)) == 0.0          # static video without violations
assert reward.reward_from_grades(g(2, 2, 2, 2, 0)) == -5.0         # worst
assert reward.reward_from_grades(g(1, 0, 0, 0, 1)) == 0.5          # minor count violation costs 2/4
assert reward.reward_from_grades(g(0, 2, 0, 0, 1)) == 0.0          # severe = 4 x minor (1/4)
assert reward.reward_from_grades(g(0, 1, 0, 0, 1)) == 0.75
assert vlm_reward.valid({**g(2, 1, 0, 0, 0), "notes": "x"}) == g(2, 1, 0, 0, 0)
assert vlm_reward.valid(g(3, 0, 0, 0, 0)) is None and vlm_reward.valid(g(0, 0, 0, 0, 2)) is None
assert vlm_reward.valid({"count": 0, "force": 0}) is None and vlm_reward.valid(None) is None
assert vlm_reward.SCHEMA["required"] == ["count", "force", "shape", "contact", "task", "notes"]
print("   formula and validation of grader answers: ok")
print("ALL CHECKS PASSED")
