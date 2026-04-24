import torch
from torch.optim import Optimizer


class TGCSRC(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        lamb=0.1,
        k=(1.0, 1.0),
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if len(betas) != 2:
            raise ValueError(f"Invalid betas parameter: {betas}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= lamb < 1.0:
            raise ValueError(f"Invalid lamb value: {lamb}")
        if not isinstance(k, (tuple, list)) or len(k) != 2:
            raise ValueError(f"Invalid k parameter: {k}")
        if k[0] < 0.0:
            raise ValueError(f"Invalid k[0] value: {k[0]}")
        if k[1] < 0.0:
            raise ValueError(f"Invalid k[1] value: {k[1]}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            lamb=lamb,
            k=k,
        )
        super().__init__(params, defaults)

    def _init_state(self, state, p, need_c):
        if state:
            return

        state["step"] = 0
        state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if need_c:
            state["c"] = torch.zeros_like(p, memory_format=torch.preserve_format)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            lamb = group["lamb"]
            k1, k2 = group["k"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("TGCSRC does not support sparse gradients")

                if wd != 0:
                    p.mul_(1 - lr * wd)

                state = self.state[p]
                need_c = g.dim() > 1
                self._init_state(state, p, need_c)
                state["step"] += 1
                t = state["step"]

                if need_c:
                    dims = tuple(range(1, g.dim()))
                    mu = g.mean(dim=dims, keepdim=True)
                    c = state["c"]
                    c.mul_(lamb).add_(mu, alpha=1 - lamb)
                    z = g - c
                else:
                    z = g

                m = state["m"]
                v = state["v"]
                m.mul_(b1).add_(z, alpha=1 - b1)
                v.mul_(b2).addcmul_(z, z, value=1 - b2)

                bc1 = 1 - b1**t
                bc2 = 1 - b2**t
                m_hat = m / bc1
                v_hat = v / bc2
                denom = v_hat.sqrt().add_(eps)
                u = m_hat / denom

                if k1 > 0:
                    w2 = (p * p).sum()
                    if w2 > eps:
                        dot = (u * p).sum()
                        a = dot / (w2 + eps)
                        u = u - k1 * torch.tanh(k2 * a) * p

                p.add_(u, alpha=-lr)

        return loss


__all__ = ["TGCSRC"]
