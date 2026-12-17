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
    g_t: Tensor | None = None  # moment-based diffusion guidance

    @property
    def gradient(self):
        """Return the moment guidance when available, otherwise the clean derivative."""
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


def tweedie(x_t, s_theta, t, alpha_t, sigma_t, *, prediction="score"):
    """Eq. 16. Compute the clean Tweedie mean from the score or epsilon."""
    if x_t.ndim < 2 or not len(x_t) or x_t.dtype not in (torch.float32, torch.float64):
        raise ValueError("Use a nonempty batched float32 or float64 x_t.")
    alpha_t = _coefficient(x_t, alpha_t)
    sigma_t = _coefficient(x_t, sigma_t)
    out = s_theta(x_t, t)
    if out.shape != x_t.shape or out.is_complex():
        raise ValueError("The prior must return a real tensor shaped like x_t.")
    out = out.to(x_t)
    if prediction == "epsilon":
        return (x_t - sigma_t * out) / alpha_t
    if prediction == "score":
        return (x_t + sigma_t.square() * out) / alpha_t
    raise ValueError("prediction must be 'score' or 'epsilon'.")


def _log_normal(A_x, y, S_t):
    if A_x.shape != y.shape or A_x.is_complex():
        raise ValueError("forward must return one real prediction per row shaped like y.")
    term = (y - A_x.double()).square() / S_t + S_t.log() + math.log(2 * math.pi)
    return -.5 * term.flatten(1).sum(1)


def _check(ll):
    for v in (ll.log_prob, ll.b_t, ll.g_t, ll.rho_j, ll.m_t):
        if v is not None and not torch.isfinite(v).all():
            raise FloatingPointError("Nonfinite GLINT result. Check units and model precision.")
    return ll


@dataclass
class Quadratic:
    """One fitted log likelihood per trajectory. All fields are detached."""
    a: Tensor          # [B,C,H,W] expansion point
    b: Tensor          # derivative of log p(y|x_0) at a
    p: Tensor          # [B,1,H,W] nonnegative precision, shared across channels
    log_ell: Tensor    # [B] normalized measurement log density at a

    def mean(self, m_t, c_t):
        return self.a + ((m_t - self.a) + c_t * self.b) / (1 + c_t * self.p)


@dataclass(kw_only=True)
class QuadraticLikelihood(Likelihood):
    """g_t is the moment-based guidance used by the original quadratic GLINT run."""
    mu_t: Tensor       # [B,C,H,W] conditional clean latent mean
    S_t: Tensor        # [B,C,H,W] diagonal of its conditional covariance
    cache: Quadratic
    refresh: bool


def _local_energy(v):
    return torch.nn.functional.avg_pool2d(
        v.square().mean(1, keepdim=True), 3, stride=1, padding=1, count_include_pad=False)


@torch.no_grad()
def _fit_quadratic(m_t, forward, y, noise_std, c_t, initial, iterations, previous_p):
    """Fit one row. Use exactly the selected optimizer start for the secant."""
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
    if not objective(a) <= center + 1e-6:
        raise FloatingPointError("The conditional fit failed to descend.")

    # One fitted secant estimates the local curvature. No random probes.
    pred0 = predict(start)
    with torch.enable_grad():
        v = a.detach().requires_grad_(True)
        pred = predict(v)
    b, = torch.autograd.grad(pred, v, (y - pred.detach()) / noise_std**2, retain_graph=True)
    h, = torch.autograd.grad(pred, v, (pred.detach() - pred0) / noise_std**2)
    ds = _local_energy(a - start)
    fallback = torch.zeros_like(ds) if previous_p is None else previous_p
    p = torch.where(ds > 1e-16, (_local_energy(h) / ds.clamp_min(1e-16)).sqrt(), fallback)
    if not torch.isfinite(b).all() or not torch.isfinite(p).all():
        raise FloatingPointError("Invalid fitted slope or curvature.")
    log_ell = _log_normal(pred.detach(), y.double(), y.new_tensor(noise_std**2, dtype=torch.float64))
    return a, b, p, log_ell


@torch.no_grad()
def glint_quadratic(x_t, forward, observation, noise_std, offsets=None, *,
                    weights=None, chunksize=2, s_theta, t, alpha_t, sigma_t,
                    prediction="score", n=1, cache=None, initializer=None, coverage=None):
    """Diagonal quadratic GLINT used throughout the 3000-step run.

    x_t is [B,C,H,W]. forward acts on a single clean latent at a time.
    Use one positive scalar measurement standard deviation. offsets and
    weights must be None. chunksize is accepted for interface compatibility.

    n counts calls from 1. t is the possibly fractional network timestep.
    Start each trajectory with cache=None and carry ll.cache to the next call.
    initializer(m_t) proposes a first fit. coverage weights later warm starts.
    Both are optional and must be supplied by the caller when needed.

    log_prob integrates the frozen quadratic against N(m_t, sigma_t^2 I).
    b_t differentiates that integral's log with respect to m_t. g_t is the
    direct moment score. mu_t and S_t are conditional clean moments.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("The quadratic fit requires autograd. Use torch.no_grad() instead.")
    if offsets is not None or weights is not None:
        raise ValueError("Quadratic GLINT uses no nodes. Set offsets and weights to None.")
    if x_t.ndim != 4 or not isinstance(n, int) or n < 1 or (n == 1) != (cache is None):
        raise ValueError("Use BCHW latents and pass the preceding cache exactly when n > 1.")
    if cache is not None and (cache.a.shape != x_t.shape or cache.a.device != x_t.device
                              or cache.a.dtype != x_t.dtype):
        raise ValueError("Cache and latent must agree in shape, device and dtype.")
    noise_std = float(noise_std)
    if not math.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("Use a positive finite scalar noise_std.")
    alpha_t = _coefficient(x_t, alpha_t)
    sigma_t = _coefficient(x_t, sigma_t)
    m_t = tweedie(x_t, s_theta, t, alpha_t, sigma_t, prediction=prediction).detach()
    c_t = sigma_t.square()
    refresh = n == 1 or n % 5 == 0
    if refresh:
        y = torch.as_tensor(observation, device=x_t.device).detach()
        if y.ndim < 2 or y.shape[0] not in (1, len(x_t)) or y.is_complex() or not y.numel():
            raise ValueError("Supply real observations with a shared or per-row batch axis.")
        if not torch.isfinite(y).all():
            raise ValueError("Observations must be finite.")
        y = y.expand(len(x_t), *y.shape[1:])
        if cache is None:
            initial = initializer(m_t) if initializer is not None else m_t
        else:
            initial = cache.mean(m_t, c_t)
            if coverage is not None:
                initial = m_t + torch.as_tensor(coverage, device=m_t.device, dtype=m_t.dtype) * (initial - m_t)
        if initial.shape != m_t.shape:
            raise ValueError("The proposed initial latent must have the same shape as m_t.")
        fits = []
        for j in range(len(x_t)):
            row = slice(j, j+1)
            c = c_t if c_t.ndim == 0 else c_t[row].reshape(())
            fits.append(_fit_quadratic(
                m_t[row], forward, y[row], noise_std, c, initial[row].detach(),
                16 if n == 1 else 3, None if cache is None else cache.p[row]))
        cache = Quadratic(*(torch.cat(parts) for parts in zip(*fits)))

    mu_t = cache.mean(m_t, c_t)
    S_t = (c_t / (1 + c_t * cache.p)).expand_as(m_t)
    b_t = (cache.b - cache.p * (m_t - cache.a)) / (1 + c_t * cache.p)
    g_t = (alpha_t / c_t) * (mu_t - m_t)

    # Complete the square, including the determinant and anchor normalizer.
    # This diagnostic is never used to rescale or temper the reverse update.
    d = m_t.double() - cache.a.double()
    b, p, c = cache.b.double(), cache.p.double(), c_t.double()
    terms = (2*b*d - p*d.square() + c*b.square()) / (1 + c*p) - torch.log1p(c*p)
    log_prob = cache.log_ell + .5 * terms.flatten(1).sum(1)
    if not torch.isfinite(mu_t).all() or not (S_t > 0).all():
        raise FloatingPointError("Invalid Gaussian moments.")
    return _check(QuadraticLikelihood(
        log_prob, b_t, log_prob.new_ones((len(x_t), 1)), m_t, g_t,
        mu_t=mu_t, S_t=S_t, cache=cache, refresh=refresh))
