"""DayPhase and the two retrained alternatives. All inputs are [batch, 5H, channels]."""

import math

import torch
from torch import nn
from torch.nn import functional as F

PROBES = ("mean_update", "no_update", "tied", "no_global", "no_fleet", "no_residual", "no_origin")


class ContextGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(46, 24)
        self.l2 = nn.Linear(72, 24)
        self.l3 = nn.Linear(24, 10)
        self.d = nn.Dropout(0.20)
        nn.init.zeros_(self.l3.weight)
        nn.init.zeros_(self.l3.bias)

    def forward(self, f, residual=True):
        a = self.d(F.gelu(self.l1(f)))
        if not residual:
            return self.l3(a)
        neighbors = torch.cat([a.roll(1, 1), a, a.roll(-1, 1)], 2)
        return self.l3(a + self.d(F.gelu(self.l2(neighbors))))


class DayPhase(nn.Module):
    """Signed mixtures for level and detail with a rank-48 global map.

    Each batch member contains the fleet at the same forecast origin. Center
    coordinates refer to lead within the forecast day, independent of wall time.
    The two alternative designs are trained separately from initialization.
    """

    def __init__(self, h=144, variant="dayphase"):
        super().__init__()
        if not isinstance(h, int) or h < 24:
            raise ValueError("h must be an integer of at least 24 samples per day")
        if variant not in ("dayphase", "pointwise", "static"):
            raise ValueError(f"Unknown variant {variant}")
        self.variant = variant
        self.h = h
        self.K = K = 48 if variant == "static" else 36
        length = 5 * h
        t = torch.arange(h, dtype=torch.float32)[None]
        centers = ((torch.arange(K, dtype=torch.float32) + 0.5) * h / K - 0.5)[:, None]
        distance = (t - centers + h / 2) % h - h / 2
        self.register_buffer("d2", (distance * K / h) ** 2)
        th = 2 * math.pi * (torch.arange(K, dtype=torch.float32) + 0.5) / K
        self.register_buffer(
            "pos", torch.stack([th.cos(), th.sin(), (2 * th).cos(), (2 * th).sin()], 1)
        )
        self.lw = nn.Parameter(torch.tensor(math.log(0.6)))
        initial = torch.tensor([0.16, 0.18, 0.20, 0.22, 0.24])
        self.w0 = nn.Parameter(initial[:, None].repeat(1, K))
        self.U0 = nn.Parameter(torch.randn(length, 48) * length**-0.5)
        self.V0 = nn.Parameter(torch.zeros(48, h))
        self.b = nn.Parameter(torch.zeros(h))
        self.v0 = nn.Parameter(self.w0.detach().clone())
        if variant == "static":
            return

        # Construct the pointwise layer first to preserve seeded initialization
        # and the random draw order of the original training implementation.
        self.gate = nn.Sequential(nn.Linear(46, 32), nn.GELU(), nn.Dropout(0.20), nn.Linear(32, 10))
        nn.init.zeros_(self.gate[3].weight)
        nn.init.zeros_(self.gate[3].bias)
        for i, q in enumerate((6.0, 4.0, 64.0)):
            B = torch.exp(-0.5 * self.d2 / q)
            self.register_buffer(f"B{i}", (B / B.sum(1, keepdim=True)).t().contiguous())
        self.m = (1, h // 24, h // 4)
        self.a = nn.Parameter(torch.zeros(3))
        self.lt = nn.Parameter(torch.log(torch.tensor([h / 48, h / 12, h / 3])))
        self.register_buffer("t", torch.arange(1, h + 1, dtype=torch.float32)[None])
        if variant == "dayphase":
            self.gate = ContextGate()

    def _features(self, z, Z, Z2, m, P, b, c):
        n, K = b * c, self.K
        sp = torch.sqrt((Z2 @ P - m.square()).clamp_min(0) + 1e-4)
        bm = Z @ self.B0
        dm = Z.mean(2)
        trail = z[:, -(self.h // 12) :].mean(1, keepdim=True) - dm[:, 4:]
        peak = torch.log1p(z.abs().amax(1, keepdim=True))
        st = torch.cat([dm, trail, peak], 1).unsqueeze(2).expand(n, 7, K)
        bs = torch.sqrt((Z2 @ self.B0 - bm.square()).clamp_min(0) + 1e-4)
        m4 = m[:, :4]
        tr = (m4.sum(1) - m4.amax(1) - m4.amin(1)) / 2
        co = 2 * (m[:, 1:] * m[:, :-1]).mean(1) / (m.square().mean(1) + 0.05)
        features = [
            m,
            sp,
            bm,
            st,
            Z @ self.B1,
            Z @ self.B2,
            bs,
            (m[:, 4] - tr).unsqueeze(1),
            co.unsqueeze(1),
        ]
        # One training mask per forecast origin, shared across the fleet.
        iv = torch.tanh((m[:, 4] - tr) / 2).reshape(b, c, K)
        k = (torch.rand(b, 1, 1, device=Z.device) < 0.5).float() if self.training else 1.0
        fm, fa = iv.mean(1, keepdim=True), iv.abs().mean(1, keepdim=True)
        for v in (fm * k, fa * k, fm / (fa + 0.05) * k):
            features.append(v.expand(b, c, K).reshape(n, 1, K) * 2)
        content = torch.tanh(torch.cat(features, 1) / 2.0).transpose(1, 2)
        return torch.cat([content, self.pos.unsqueeze(0).expand(n, K, 4)], 2)

    def forward(self, x, *, probe=None, return_weights=False):
        """Optionally return level and detail weights, each [B, C, 5, H]."""
        if x.ndim != 3 or x.shape[1] != 5 * self.h or min(x.shape) == 0:
            raise ValueError(f"Expected a nonempty [B, {5 * self.h}, C] input")
        if probe is not None and (
            probe not in PROBES or self.training or self.variant != "dayphase"
        ):
            raise ValueError("Frozen probes apply only to the full model in evaluation mode")
        b, length, c = x.shape
        s = x.transpose(1, 2).reshape(b * c, length)
        mu = s.mean(1, keepdim=True)
        sd = torch.sqrt(s.var(1, keepdim=True, unbiased=False) + 1e-6)
        z = (s - mu) / sd
        Z = z.reshape(b * c, 5, self.h)
        G = torch.exp(-0.5 * self.d2 * torch.exp(-2 * self.lw))
        N = G / G.sum(0, keepdim=True)
        P = (G / G.sum(1, keepdim=True)).t()
        Z2 = Z.square() if self.variant != "static" else None
        m = Z @ P
        W, V = self.w0, self.v0
        if self.variant != "static" and probe != "no_update":
            f = self._features(z, Z, Z2, m, P, b, c)
            if probe == "no_fleet":
                f[:, :, 39:42] = 0
            out = self.gate(f, residual=False) if probe == "no_residual" else self.gate(f)
            g = 0.35 * torch.tanh(out.transpose(1, 2))
            if probe == "mean_update":
                g = g.mean(2, keepdim=True)
            W, V = W + g[:, :5], V + g[:, 5:]
        if probe == "tied":
            V = W
        # v times the observation plus (w-v) times the smoothed level.
        y = ((V @ N) * Z + ((W - V) @ N) * (m @ N)).sum(1)
        if probe != "no_global":
            y = y + (z @ self.U0) @ self.V0 + self.b
        if self.variant != "static" and probe != "no_origin":
            r = Z[:, 4] - y
            e = torch.stack([r[:, -q:].mean(1) for q in self.m], 1)
            y = y + e @ (self.a[:, None] * torch.exp(-self.t * torch.exp(-self.lt)[:, None]))
        pred = (y * sd + mu).reshape(b, c, self.h).transpose(1, 2)
        if return_weights:

            def interpolate(weights):
                return (weights @ N).expand(b * c, 5, self.h).reshape(b, c, 5, self.h)

            return pred, interpolate(W), interpolate(V)
        return pred
