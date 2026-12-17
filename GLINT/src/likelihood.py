from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass
class Likelihood:
    log_prob: Tensor         # [B] log density including Gaussian normalizers
    b_t: Tensor              # clean-mean derivative with local quantities frozen
    rho_j: Tensor            # [B,K] responsibilities
    m_t: Tensor              # detached Tweedie mean
    g_t: Tensor | None = None  # diffusion-state score when requested

    @property
    def gradient(self):
        """Clean derivative for glint/local, noisy-state derivative for glint_vjp."""
        return self.b_t if self.g_t is None else self.g_t

    @property
    def responsibilities(self):
        return self.rho_j

    @property
    def ess(self):
        return self.rho_j.square().sum(1).reciprocal()


def fixed_nodes(x_t: Tensor, count: int, seed: int, *, gaussian=True) -> Tensor:
    """Optional reusable z_j of shape [K, *shape]. Apply L_t before use."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    shape = x_t.shape[1:]
    if gaussian:
        z = torch.randn(((count + 1) // 2, *shape), generator=rng, dtype=x_t.dtype)
        return torch.cat((z, -z[:count // 2])).to(x_t.device)
    return (2 * torch.randint(2, (count, *shape), generator=rng) - 1).to(x_t)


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
    """Eq. 16. Compute m_t from a callable, preserving its graph for the VJP."""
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


def _data(m_t, observation, noise_std):
    y = torch.as_tensor(observation, device=m_t.device)
    if y.is_complex() or y.ndim < 2 or y.shape[0] not in (1, len(m_t)) or not y.numel():
        raise ValueError("Expected real observations with an explicit batch axis.")
    y = y.detach().double().expand(len(m_t), *y.shape[1:])
    std = torch.as_tensor(noise_std, device=y.device, dtype=torch.float64).detach()
    Sigma_y = torch.broadcast_to(std, y.shape).square()  # diagonal entries only
    if not torch.isfinite(y).all() or not torch.isfinite(Sigma_y).all() or (std <= 0).any():
        raise ValueError("Check the observations and positive finite noise_std.")
    return y, Sigma_y


def _nodes(m_t, offsets, weights, chunksize):
    if not isinstance(chunksize, int) or chunksize < 1:
        raise ValueError("chunksize must be a positive integer.")
    if offsets is None:
        raise ValueError("Supply offsets L_t z_j as a tensor.")
    delta = torch.as_tensor(offsets, device=m_t.device, dtype=m_t.dtype).detach()
    if delta.ndim == m_t.ndim:
        delta = delta.unsqueeze(0).expand(len(m_t), *delta.shape)
    if (delta.ndim != m_t.ndim + 1 or delta.shape[0] != len(m_t)
            or delta.shape[2:] != m_t.shape[1:] or not delta.shape[1] or not torch.isfinite(delta).all()):
        raise ValueError("offsets must be finite [K,*shape] or [B,K,*shape].")
    K = delta.shape[1]
    if weights is None:
        log_w_j = torch.full((K,), -math.log(K), device=m_t.device, dtype=torch.float64)
    else:
        w_j = torch.as_tensor(weights, device=m_t.device, dtype=torch.float64).detach()
        if w_j.shape != (K,) or not torch.isfinite(w_j).all() or (w_j < 0).any() or not (w_j > 0).any():
            raise ValueError("Expected K finite nonnegative weights with positive sum.")
        log_w_j = w_j.log().log_softmax(0)
    return delta, log_w_j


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


def _eq25(m_t, A, observation, noise_std, offsets, weights, chunksize):
    """Frozen L_t z_j and w_j. Evaluate the nonlinear forward map at every node."""
    y, Sigma_y = _data(m_t, observation, noise_std)
    delta, log_w_j = _nodes(m_t, offsets, weights, chunksize)
    B = len(m_t)
    values, derivatives = [], []
    for delta_j in delta.split(chunksize, 1):
        k = delta_j.size(1)
        x_0 = (m_t[:, None] + delta_j).flatten(0, 1).requires_grad_(True)
        log_ell_j = _log_normal(A(x_0), y.repeat_interleave(k, 0), Sigma_y.repeat_interleave(k, 0))
        d_j, = torch.autograd.grad(log_ell_j.sum(), x_0)
        values.append(log_ell_j.detach().reshape(B, k))
        derivatives.append(d_j.reshape(B, k, *m_t.shape[1:]))
    logits = torch.cat(values, 1) + log_w_j
    rho_j = logits.softmax(1)
    d_j = torch.cat(derivatives, 1).flatten(2)
    b_t = (rho_j.to(d_j).unsqueeze(-1) * d_j).sum(1).reshape_as(m_t)
    return Likelihood(logits.logsumexp(1), b_t, rho_j, m_t)


def _pullback(x_t, m_t, b_t):
    """J_{m_t}^T b_t. Scale and undo per row for mixed precision."""
    scale = b_t.abs().flatten(1).amax(1).clamp_min(1e-10)
    scale = scale.view(-1, *([1] * (x_t.ndim - 1)))
    g_t, = torch.autograd.grad(m_t, x_t, grad_outputs=b_t.detach() / scale)
    return g_t * scale


@torch.enable_grad()
def glint(x_t, forward, observation, noise_std, offsets, *, weights=None, chunksize=2,
          s_theta, t, alpha_t, sigma_t, prediction="score"):
    """Eq. 25. Return the log mixture, rho_j and its clean derivative b_t."""
    with torch.no_grad():
        m_t = tweedie(x_t, s_theta, t, alpha_t, sigma_t, prediction=prediction).detach()
    return _check(_eq25(m_t, forward, observation, noise_std, offsets, weights, chunksize))


@torch.enable_grad()
def glint_vjp(x_t, forward, observation, noise_std, offsets, *, weights=None, chunksize=2,
              s_theta, t, alpha_t, sigma_t, prediction="score"):
    """Eq. 25 and g_t = J_{m_t}(x_t)^T b_t. The scalar is identical to glint."""
    x_t = x_t.detach().requires_grad_(True)
    m_t = tweedie(x_t, s_theta, t, alpha_t, sigma_t, prediction=prediction)
    ll = _eq25(m_t.detach(), forward, observation, noise_std, offsets, weights, chunksize)
    ll.g_t = _pullback(x_t, m_t, ll.b_t)
    return _check(ll)


@torch.enable_grad()
def glint_local(x_t, forward, observation, noise_std, offsets, *, weights=None, chunksize=2,
                s_theta, t, alpha_t, sigma_t, prediction="score", fd_step=.003):
    """Eq. 21 with frozen diagonal pushforward. Offsets are L_t times probes."""
    if fd_step is not None and not (math.isfinite(fd_step) and fd_step > 0):
        raise ValueError("Use a positive finite fd_step or None for exact JVPs.")
    with torch.no_grad():
        m_t = tweedie(x_t, s_theta, t, alpha_t, sigma_t, prediction=prediction).detach()
    y, Sigma_y = _data(m_t, observation, noise_std)
    delta, log_w_j = _nodes(m_t, offsets, weights, chunksize)
    w_j = log_w_j.exp()
    S_t = Sigma_y.clone()
    with torch.no_grad():
        for start in range(0, delta.shape[1], chunksize):
            d = delta[:, start:start+chunksize]
            k = d.size(1)
            if fd_step is None:
                J_delta = torch.stack([torch.func.jvp(forward, (m_t,), (v.contiguous(),))[1]
                                       for v in d.unbind(1)], 1)
            else:
                plus = (m_t[:, None] + fd_step * d).flatten(0, 1)
                minus = (m_t[:, None] - fd_step * d).flatten(0, 1)
                both = forward(torch.cat((plus, minus)))
                if both.shape != (2 * len(m_t) * k, *y.shape[1:]) or both.is_complex():
                    raise ValueError("Unexpected forward output for local probes.")
                p, q = both.chunk(2)
                J_delta = ((p - q) / (2 * fd_step)).reshape(len(m_t), k, *y.shape[1:])
            if J_delta.shape != (len(m_t), k, *y.shape[1:]) or J_delta.is_complex():
                raise ValueError("Expected a real directional derivative for each measurement.")
            w = w_j[start:start+k].reshape(1, k, *([1] * (y.ndim - 1)))
            S_t.add_((w * J_delta.double().square()).sum(1))
    u = m_t.detach().requires_grad_(True)
    log_prob = _log_normal(forward(u), y, S_t)
    b_t, = torch.autograd.grad(log_prob.sum(), u)
    return _check(Likelihood(log_prob.detach(), b_t, y.new_ones((len(y), 1)), m_t))
