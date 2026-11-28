"""Phase 2b (E1) -- MedSAM (ViT-B, HF `wanglab/medsam-vit-base`) as a foundation-model baseline.

2D, slice-wise on axial slices. RGB input = (FLAIR, T1Gd, T2), each clipped to its 0.5/99.5 brain percentiles and
scaled to [0, 1]; then the SamImageProcessor steps (resize longest edge to 1024, ImageNet normalisation, pad to 1024).
Prompts: ORACLE boxes = bounding box of the reference mask of each region (WT, TC, ET) in each slice, enlarged by
`margin` px. Slices without reference tumour are predicted as background (the box tells MedSAM where the tumour is,
so all results are an upper bound). Uncertainty: K box prompts, the first unperturbed and K-1 with every edge
shifted by U{-jitter..jitter} px (prompt-perturbation TTA); evaluate.py averages them like TTA/MC samples.
"""
import zlib

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
RGB = (3, 1, 2)          # MODS order (t1n, t1c, t2w, t2f) -> FLAIR, T1Gd, T2


class MedSAM:
    def __init__(self, model_id, device, K=5, jitter=5, margin=5):
        from transformers import SamModel
        self.m = SamModel.from_pretrained(model_id).to(device).eval()
        self.device, self.K, self.jitter, self.margin = device, K, jitter, margin
        self.mean, self.std = MEAN.to(device), STD.to(device)

    @torch.no_grad()
    def predict(self, x, y, brain, cid):
        """x: (1, 4, X, Y, Z) z-scored (possibly shifted); y: (3, X, Y, Z) reference regions; brain: (X, Y, Z).
        Returns K probability volumes (3, X, Y, Z)."""
        X, Y, Z = y.shape[1:]
        img = x[0, list(RGB)].clone()
        for c in range(3):
            v = img[c][brain]
            if v.numel() > 2_000_000:
                v = v[torch.randperm(v.numel(), device=v.device)[:2_000_000]]
            lo, hi = torch.quantile(v.float(), torch.tensor([0.005, 0.995], device=v.device))
            img[c] = ((img[c] - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1) * brain
        s = 1024.0 / max(X, Y)
        h, w = int(round(X * s)), int(round(Y * s))
        out = torch.zeros((self.K, 3, X, Y, Z), device=self.device)
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        zs = torch.where((y > 0.5).any(0).any(0).any(0))[0].tolist()               # slices with reference tumour
        for z in zs:
            sl = img[:, :, :, z][None]                                          # (1, 3, X, Y): rows = X, cols = Y
            r = F.interpolate(sl, size=(h, w), mode="bilinear", align_corners=False)
            r = F.pad((r - self.mean) / self.std, (0, 1024 - w, 0, 1024 - h))
            emb = self.m.get_image_embeddings(pixel_values=r)
            boxes, idx = [], []
            for ri in range(3):
                msk = y[ri, :, :, z] > 0.5
                if not msk.any():
                    continue
                rows = torch.where(msk.any(1))[0]; cols = torch.where(msk.any(0))[0]
                b0 = np.array([int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())], float)
                b0 += [-self.margin, -self.margin, self.margin, self.margin]
                for k in range(self.K):
                    b = b0 + (0 if k == 0 else rng.integers(-self.jitter, self.jitter + 1, 4))
                    b[[0, 2]] = np.clip(b[[0, 2]], 0, Y - 1); b[[1, 3]] = np.clip(b[[1, 3]], 0, X - 1)
                    boxes.append((b * s).tolist()); idx.append((ri, k))
            if not boxes:
                continue
            B = torch.tensor(boxes, dtype=torch.float32, device=self.device)[None]     # (1, nb, 4) xyxy
            o = self.m(image_embeddings=emb, input_boxes=B, multimask_output=False)
            lm = o.pred_masks[0, :, 0].float()                                          # (nb, 256, 256) logits
            up = F.interpolate(lm[:, None], size=(1024, 1024), mode="bilinear", align_corners=False)[:, :, :h, :w]
            up = F.interpolate(up, size=(X, Y), mode="bilinear", align_corners=False)[:, 0]
            pr = torch.sigmoid(up)
            for (ri, k), pm in zip(idx, pr):
                out[k, ri, :, :, z] = pm
        return [out[k] for k in range(self.K)]
