"""Phase-2 training objectives (region-based WT/TC/ET, sigmoid outputs).

name       out-ch  family (survey code)       definition
dicece        3    baseline (Phase 1)          Dice + BCE
dicefocal     3    T1 calibration loss         Dice + focal (gamma=2)            [Mukhoti et al. 2020]
ls            3    T1 label smoothing          Dice + BCE on targets y(1-e)+e/2, e=0.1
mbls          3    T1 margin-based LS          Dice + BCE + lam*relu(|z|-m), m=10, lam=0.1 [Liu et al. 2022]
edl           6    A4 evidential (Beta)        Dice(p) + E_Beta[BCE] + annealed KL(misleading evidence || Beta(1,1))
                                               [Sensoy et al. 2018, binary/Beta form per region]
All losses take float32 logits (B, C, ...) and float targets (B, 3, ...).
"""
import torch
import torch.nn.functional as F

LOSSES = ("dicece", "dicefocal", "ls", "mbls", "edl")


def n_outputs(name):
    return 6 if name == "edl" else 3


def soft_dice_loss(p, y, eps=1e-5):
    """batch-Dice over (B, *spatial) per channel, mean over channels (same as MONAI batch=True)."""
    dims = [0] + list(range(2, p.ndim))
    inter = (p * y).sum(dims)
    den = p.sum(dims) + y.sum(dims)
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def edl_params(logits):
    """6-channel logits -> alpha, beta (B, 3, ...) of a Beta distribution per region."""
    ev = F.softplus(logits.float()).clamp(max=1e4)
    return ev[:, :3] + 1.0, ev[:, 3:] + 1.0


def to_prob(logits, loss_name, temperature=None):
    """Network output -> foreground probability (B, 3, ...). temperature: tensor (3,) or None."""
    if loss_name == "edl":
        a, b = edl_params(logits)
        return a / (a + b)
    z = logits.float()
    if temperature is not None:
        z = z / temperature.view(1, -1, *([1] * (z.ndim - 2)))
    return torch.sigmoid(z)


def _kl_beta_uniform(a, b):
    """KL(Beta(a,b) || Beta(1,1))."""
    lnB = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    return -lnB + (a - 1) * torch.digamma(a) + (b - 1) * torch.digamma(b) - (a + b - 2) * torch.digamma(a + b)


class Loss:
    def __init__(self, name, ls_eps=0.1, mbls_margin=10.0, mbls_lam=0.1, focal_gamma=2.0,
                 edl_kl=0.2, edl_anneal_epochs=50):
        if name not in LOSSES:
            raise ValueError(name)
        self.name = name
        self.ls_eps, self.m, self.lam, self.gamma = ls_eps, mbls_margin, mbls_lam, focal_gamma
        self.edl_kl, self.edl_anneal = edl_kl, edl_anneal_epochs
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __call__(self, logits, y):
        z = logits.float()
        if self.name == "edl":
            a, b = edl_params(z)
            s = a + b
            p = a / s
            ce = y * (torch.digamma(s) - torch.digamma(a)) + (1 - y) * (torch.digamma(s) - torch.digamma(b))
            at = y + (1 - y) * a        # keep only misleading evidence
            bt = (1 - y) + y * b
            kl = _kl_beta_uniform(at, bt)
            lam = self.edl_kl * min(1.0, self.epoch / max(1, self.edl_anneal))
            return soft_dice_loss(p, y) + ce.mean() + lam * kl.mean()
        p = torch.sigmoid(z)
        dice = soft_dice_loss(p, y)
        if self.name == "dicece":
            return dice + F.binary_cross_entropy_with_logits(z, y)
        if self.name == "ls":
            yt = y * (1 - self.ls_eps) + 0.5 * self.ls_eps
            return dice + F.binary_cross_entropy_with_logits(z, yt)
        if self.name == "mbls":
            return dice + F.binary_cross_entropy_with_logits(z, y) + self.lam * F.relu(z.abs() - self.m).mean()
        if self.name == "dicefocal":
            bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            pt = torch.exp(-bce)
            return dice + ((1 - pt) ** self.gamma * bce).mean()
        raise AssertionError
