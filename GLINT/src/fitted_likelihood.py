from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass
class Likelihood:
    log_prob: Tensor         # [B] log integral of the local surrogate
    b_t: Tensor              # clean-mean derivative with local quantities frozen
    rho_j: Tensor            # [B,1] ones for interface compatibility
    m_t: Tensor              # detached Tweedie mean
    g_t: Tensor | None = None  # guidance used by the fitted-mode run

    @property
    def gradient(self):
        """Return the applied guidance when available, otherwise the clean derivative."""
        return self.b_t if self.g_t is None else self.g_t

    @property
    def responsibilities(self):
        return self.rho_j

    @property
    def ess(self):
        return self.rho_j.square().sum(1).reciprocal()


def _coefficient(x_t, value):
    a = torch.as_tensor(value, device=x_t.device, dtype=x_t.dtype).detach()
    if a.numel() == 1:
        a = a.reshape(())
    elif a.shape[0] == len(x_t) and a.numel() == len(x_t):
        a = a.reshape(-1, *([1] * (x_t.ndim - 1)))
    else:
        raise ValueError("Expected a scalar or one coefficient per batch row.")
    if not torch.isfinite(a).all() or (a <= 0).any():
        raise ValueError("alpha_t and sigma_t must be positive and finite.")
    return a


@dataclass
class FittedMode:
    a: Tensor                  # clean mode at the last fit
    m: Tensor                  # Tweedie mean at that fit
    c: Tensor                  # prior variance at that fit
    p: Tensor                  # smoothed diagonal precision for transport
    log_ell: Tensor            # measurement log density at a
    probe_states: tuple        # independent of diffusion noise

    def transport(self, m_t, c_t):
        b = (self.a - self.m) / self.c
        return self.a + (m_t - self.a + c_t * b) / (1 + c_t * self.p)


@dataclass(kw_only=True)
class FittedLikelihood(Likelihood):
    mu_t: Tensor               # fitted or transported clean mode
    cache: FittedMode
    refresh: bool
    iterations: int            # L-BFGS iteration limit, zero on transport calls
    transport: str             # "vjp" or "moment"
    cap: Tensor                # [B] multiplier on the uncapped guidance
    raw_g_t: Tensor


def _mean_and_epsilon(x_t, s_theta, t, alpha_t, sigma_t, prediction):
    out = s_theta(x_t, t)
    if out.shape != x_t.shape or out.is_complex():
        raise ValueError("Expected a real network output with the same shape as x_t.")
    out = out.to(x_t)
    if prediction == "epsilon":
        return (x_t - sigma_t * out) / alpha_t, out
    if prediction == "score":
        return (x_t + sigma_t.square() * out) / alpha_t, -sigma_t * out
    raise ValueError("prediction must be 'score' or 'epsilon'.")


def tweedie(x_t, s_theta, t, alpha_t, sigma_t, *, prediction="score"):
    """Clean Tweedie mean, with its input derivatives available to the caller."""
    alpha_t, sigma_t = _coefficient(x_t, alpha_t), _coefficient(x_t, sigma_t)
    return _mean_and_epsilon(x_t, s_theta, t, alpha_t, sigma_t, prediction)[0]


@torch.no_grad()
def encoder_proposal(m_t, encode, observation, keep):
    """Optional first-fit initializer for inpainting in [-1,1] measurement units.

    Pass initializer=lambda m: encoder_proposal(m, encode, observation, keep).
    encode maps a centered image to a clean latent, including any scale factor.
    keep is a Boolean visibility mask. No output pixels are replaced.
    """
    keep = keep.to(m_t.device)
    y = torch.as_tensor(observation, device=m_t.device, dtype=m_t.dtype)
    if (keep.ndim != 2 or keep.dtype != torch.bool or y.ndim != 3
            or y.shape[0] not in (1, len(m_t)) or y.shape[-1] != keep.sum()):
        raise ValueError("Expected a 2D visibility mask and [B,C,N_visible] data.")
    adjoint = y.new_zeros((*y.shape[:2], keep.numel()))
    y01 = (y + 1) * .5
    adjoint.index_copy_(2, keep.flatten().nonzero().flatten(), 2*y01 - 1)
    z = encode(adjoint.view(*y.shape[:2], *keep.shape))
    if z.shape[1:] != m_t.shape[1:] or len(z) not in (1, len(m_t)):
        raise ValueError("Expected an encoded latent matching m_t.")
    cover = torch.nn.functional.adaptive_avg_pool2d(keep.to(m_t)[None, None], m_t.shape[-2:])
    interior = torch.nn.functional.avg_pool2d(cover, 5, stride=1, padding=2, count_include_pad=False)
    return m_t + (.95 * interior.pow(5)) * (z - m_t)


@torch.no_grad()
def _fit_mode(m_t, forward, y, noise_std, c_t, initial, iterations):
    """Minimize measurement chi-square plus the clean conditional prior penalty."""
    def predict(v):
        pred = forward(v)
        if pred.shape != y.shape or pred.is_complex():
            raise ValueError("forward must return real measurements with the same shape as y.")
        return pred

    def objective(v):
        chi2 = ((predict(v).double() - y.double()) / noise_std).square().sum()
        prior_cost = (v.double() - m_t.double()).square().sum() / c_t
        return chi2 + prior_cost

    center = objective(m_t)
    start = initial if objective(initial) < center else m_t
    v = start.clone().requires_grad_(True)
    scale = 0.5 / y.numel()
    solver = torch.optim.LBFGS(
        [v], lr=1., max_iter=iterations, max_eval=int(1.4 * iterations) + 5,
        history_size=32, tolerance_grad=1e-10, tolerance_change=1e-11,
        line_search_fn="strong_wolfe")

    @torch.enable_grad()
    def closure():
        solver.zero_grad(set_to_none=True)
        loss = objective(v) * scale
        v.grad, = torch.autograd.grad(loss, v)
        if not torch.isfinite(loss) or not torch.isfinite(v.grad).all():
            raise FloatingPointError("Nonfinite conditional fit.")
        return loss

    solver.step(closure)
    a = v.detach()
    pred = predict(a)
    chi2 = ((pred.double() - y.double()) / noise_std).square().sum()
    cost = (a.double() - m_t.double()).square().sum() / c_t
    if not chi2 + cost <= center + 1e-6:
        raise FloatingPointError("The conditional fit failed to descend.")
    log_ell = -.5 * (chi2 + y.numel() * math.log(2 * math.pi * noise_std**2))
    return a, log_ell


@torch.no_grad()
def _precision(forward, a, noise_std, rng):
    """Two measurement-space Rademacher probes of diag(J^T J / noise_std²)."""
    with torch.enable_grad():
        v = a.detach().requires_grad_(True)
        h = forward(v)
    p = torch.zeros_like(a)
    for i in range(2):
        sign = torch.randint(2, h.shape, generator=rng, device=h.device).to(h) * 2 - 1
        w, = torch.autograd.grad(h, v, grad_outputs=sign / noise_std, retain_graph=i == 0)
        p.add_(w.square())
    return torch.nn.functional.avg_pool2d(p / 2, 3, stride=1, padding=1, count_include_pad=False)


def _log_integral(cache, m_t, c_t):
    """Diagnostic integral of the frozen Gaussian used for mode transport."""
    d = m_t.double() - cache.a.double()
    b = ((cache.a - cache.m) / cache.c).double()
    p, c = cache.p.double(), c_t.double()
    terms = (2*b*d - p*d.square() + c*b.square()) / (1 + c*p) - torch.log1p(c*p)
    return cache.log_ell + .5 * terms.flatten(1).sum(1)


@torch.no_grad()
def glint_fitted(x_t, forward, observation, noise_std, offsets=None, *,
                 weights=None, chunksize=2, s_theta, t, alpha_t, sigma_t,
                 prediction="score", n=1, cache=None, initializer=None,
                 coverage=None, c_t=None, vjp_steps=210):
    """Fitted-mode GLINT with the original 300-call refresh schedule.

    x_t is float32/64 BCHW. forward acts on one clean latent at a time and
    returns predictions in the same units as observation. Use a differentiable
    s_theta(x_t, t) for the denoiser VJP on calls 1 through vjp_steps. For the original
    DDPM arithmetic pass c_t=1-alpha_bar_t, sigma_t=sqrt(c_t) and
    alpha_t=sqrt(alpha_bar_t). The default is c_t=sigma_t**2.

    initializer(m_t) gives the optional first starting point. For inpainting,
    set coverage to the observed fraction in each latent cell, shape [1,1,H,W].
    Leave offsets and weights at None. chunksize is accepted for compatibility.

    mu_t is the fitted or transported mode. b_t=(mu_t-m_t)/c_t. g_t includes
    the original VJP cap, followed by uncapped moment guidance. Set vjp_steps
    to 0 for moment only, 300 for VJP only, or 210 for the original split.
    log_prob is the integral of the frozen local surrogate, an additional
    diagnostic. The original method uses the mode shift for guidance.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Fitted GLINT requires autograd. Use torch.no_grad() instead.")
    if offsets is not None or weights is not None:
        raise ValueError("Fitted GLINT does not use mixture offsets or weights.")
    if x_t.ndim != 4 or not len(x_t) or x_t.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected a nonempty float32 or float64 BCHW tensor.")
    if not isinstance(n, int) or not 1 <= n <= 300 or (n == 1) != (cache is None):
        raise ValueError("Use n=1,...,300 and supply a preceding cache when n > 1.")
    if type(vjp_steps) is not int or not 0 <= vjp_steps <= 300:
        raise ValueError("vjp_steps must be an integer from 0 to 300.")
    if cache is not None and (cache.a.shape != x_t.shape or cache.a.device != x_t.device
                              or cache.a.dtype != x_t.dtype):
        raise ValueError("Cache and latent must agree in shape, device and dtype.")
    noise_std = float(noise_std)
    if not math.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("Use a positive finite scalar noise_std.")
    alpha_t, sigma_t = _coefficient(x_t, alpha_t), _coefficient(x_t, sigma_t)
    c_t = sigma_t.square() if c_t is None else _coefficient(x_t, c_t)
    use_vjp = n <= vjp_steps
    with torch.set_grad_enabled(use_vjp):
        x = x_t.detach().requires_grad_(use_vjp)
        mean, eps = _mean_and_epsilon(x, s_theta, t, alpha_t, sigma_t, prediction)
    m_t, eps = mean.detach(), eps.detach()
    refresh = n == 1 or n % 10 == 0 or (n > 260 and n % 5 == 0) or n > 290
    iterations = 0
    if cache is not None:
        mu_t = cache.transport(m_t, c_t)
    if refresh:
        y = torch.as_tensor(observation, device=x_t.device).detach()
        if (y.ndim < 2 or y.shape[0] not in (1, len(x_t)) or y.is_complex()
                or not y.numel() or not torch.isfinite(y).all()):
            raise ValueError("Expected finite observations with a shared or per-row batch axis.")
        y = y.expand(len(x_t), *y.shape[1:])
        cover = 1. if coverage is None else coverage
        cover = torch.as_tensor(cover, device=x.device, dtype=x.dtype).detach()
        if not ((cover >= 0) & (cover <= 1)).all():
            raise ValueError("Coverage must lie in [0,1].")
        cover = torch.broadcast_to(cover, x.shape)
        if n == 1:
            initial = initializer(m_t) if initializer is not None else m_t
        else:
            initial = m_t + cover * (mu_t - m_t)
        if initial.shape != m_t.shape:
            raise ValueError("The initial latent must match m_t.")
        iterations = 65 if n == 1 else 120 if n == 300 else 22 if n > 290 else 12 if n > 260 else 7
        fits, precisions, logs, states = [], [], [], []
        for j in range(len(x)):
            row = slice(j, j + 1)
            c = c_t if c_t.ndim == 0 else c_t[row].reshape(())
            a, log_ell = _fit_mode(m_t[row], forward, y[row], noise_std, c, initial[row].detach(), iterations)
            # Each original trajectory restarted this separate probe stream at 9251.
            rng = torch.Generator(device=x.device)
            if cache is None:
                rng.manual_seed(9251)
            else:
                rng.set_state(cache.probe_states[j])
            p = _precision(forward, a, noise_std, rng) * cover[row] if n < 290 else torch.zeros_like(a)
            fits.append(a)
            precisions.append(p)
            logs.append(log_ell)
            states.append(rng.get_state())
        mu_t = torch.cat(fits)
        cache = FittedMode(mu_t, m_t, c_t, torch.cat(precisions), torch.stack(logs), tuple(states))

    b_t = (mu_t - m_t) / c_t
    if use_vjp:
        scale = b_t.abs().flatten(1).amax(1).clamp_min(1e-10).view(-1, 1, 1, 1)
        grad, = torch.autograd.grad(mean, x, grad_outputs=b_t / scale)
        raw_g_t = grad * scale
        prior_norm = (eps / sigma_t).flatten(1).norm(dim=1)
        cap = (.85 * prior_norm / raw_g_t.flatten(1).norm(dim=1).clamp_min(1e-10)).clamp_max(1.)
        g_t = raw_g_t * cap.view(-1, 1, 1, 1)
    else:
        raw_g_t = g_t = alpha_t * (mu_t - m_t) / c_t
        cap = x.new_ones(len(x))
    log_prob = _log_integral(cache, m_t, c_t)
    if not all(torch.isfinite(v).all() for v in (m_t, mu_t, b_t, g_t, log_prob, cache.p)):
        raise FloatingPointError("Nonfinite fitted-mode likelihood.")
    return FittedLikelihood(log_prob, b_t, log_prob.new_ones((len(x), 1)), m_t, g_t,
                            mu_t=mu_t, cache=cache, refresh=refresh, iterations=iterations,
                            transport="vjp" if use_vjp else "moment", cap=cap, raw_g_t=raw_g_t)
