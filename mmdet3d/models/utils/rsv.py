import torch
from torch import nn


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class RadialScaleTorch(nn.Module):
    """Radial scaling used by RSV."""

    def __init__(self, r_far=50.0, s_max=2.0, beta=1.5, eps=1e-6):
        super().__init__()
        self.r_far = float(r_far)
        self.s_max = float(s_max)
        self.beta = float(beta)
        self.eps = float(eps)

        assert self.r_far > 0
        assert self.s_max >= 1.0

        self.scale_delta = self.s_max - 1.0
        self.beta_over_r_far = self.beta / max(self.r_far, self.eps)
        self.inv_s_max = 1.0 / max(self.s_max, 1.0)

    @classmethod
    def from_cfg(cls, cfg):
        if not _cfg_get(cfg, 'enabled', False):
            return None
        return cls(
            r_far=_cfg_get(cfg, 'r_far', 50.0),
            s_max=_cfg_get(cfg, 's_max', 2.0),
            beta=_cfg_get(cfg, 'beta', 1.5),
            eps=_cfg_get(cfg, 'eps', 1e-6),
        )

    def s_of_r(self, r):
        return 1.0 + self.scale_delta * torch.exp(-self.beta_over_r_far * r)

    def warp_points(self, xyz):
        xyz = xyz.float()
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        r = torch.sqrt(x * x + y * y)
        s = self.s_of_r(r)
        return torch.stack([x * s, y * s, z], dim=-1)

    def inv_warp_points(self, uvw, max_iters=6):
        uvw = uvw.float()
        if uvw.numel() == 0:
            return uvw

        u, v, w = uvw[:, 0], uvw[:, 1], uvw[:, 2]
        rho = torch.sqrt(u * u + v * v)

        x = torch.zeros_like(u)
        y = torch.zeros_like(v)
        nonzero = rho > 0
        if not torch.any(nonzero):
            return torch.stack([x, y, w], dim=-1)

        rho_nz = rho[nonzero]
        u_nz = u[nonzero]
        v_nz = v[nonzero]

        r_min = rho_nz * self.inv_s_max
        r_max = rho_nz

        init_scale = 1.0 + self.scale_delta * torch.exp(
            -self.beta_over_r_far * r_min)
        r = torch.clamp(rho_nz / init_scale, min=r_min, max=r_max)

        for _ in range(max(max_iters, 1)):
            exp_term = torch.exp(-self.beta_over_r_far * r)
            s = 1.0 + self.scale_delta * exp_term
            deriv = s - r * self.scale_delta * self.beta_over_r_far * exp_term
            step = (s * r - rho_nz) / (deriv + self.eps)
            r = torch.clamp(r - step, min=r_min, max=r_max)

        scale = r / torch.clamp(rho_nz, min=self.eps)
        x[nonzero] = u_nz * scale
        y[nonzero] = v_nz * scale
        return torch.stack([x, y, w], dim=-1)


class RSVBoxAdapter:
    """Approximate box warp used by RSV."""

    def __init__(self, scaler):
        self.scaler = scaler

    def warp_boxes(self, boxes):
        boxes = boxes.clone().float()
        if boxes.numel() == 0:
            return boxes

        x, y = boxes[..., 0], boxes[..., 1]
        r = torch.sqrt(x * x + y * y + self.scaler.eps)
        s = self.scaler.s_of_r(r)
        boxes[..., 0] = x * s
        boxes[..., 1] = y * s
        boxes[..., 3] = boxes[..., 3] * s
        boxes[..., 4] = boxes[..., 4] * s
        return boxes

    def inv_warp_boxes(self, boxes):
        boxes = boxes.clone().float()
        if boxes.numel() == 0:
            return boxes

        xyz = self.scaler.inv_warp_points(boxes[..., 0:3].reshape(-1, 3))
        boxes[..., 0:3] = xyz.reshape_as(boxes[..., 0:3])

        x, y = boxes[..., 0], boxes[..., 1]
        r = torch.sqrt(x * x + y * y + self.scaler.eps)
        s = torch.clamp(self.scaler.s_of_r(r), min=self.scaler.eps)
        boxes[..., 3] = boxes[..., 3] / s
        boxes[..., 4] = boxes[..., 4] / s
        return boxes
