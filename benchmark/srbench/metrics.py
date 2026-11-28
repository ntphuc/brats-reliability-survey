"""Per-case segmentation metrics (BraTS conventions for empty masks)."""
import numpy as np
from scipy import ndimage

HD_EMPTY = 373.1287  # BraTS value when exactly one of pred/gt is empty (image diagonal)
_STRUCT = ndimage.generate_binary_structure(3, 1)


def dice(pred, gt):
    p, g = pred.sum(), gt.sum()
    if p == 0 and g == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / (p + g))


def _surface(m):
    return m & ~ndimage.binary_erosion(m, structure=_STRUCT)


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return HD_EMPTY
    idx = np.where(pred | gt)  # crop to union bbox (+margin): EDT values are unchanged
    sl = tuple(slice(max(int(i.min()) - 2, 0), int(i.max()) + 3) for i in idx)
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return float(max(np.percentile(dt_g[sp], 95), np.percentile(dt_p[sg], 95)))


def region_metrics(pred_regions, gt_regions, names=("WT", "TC", "ET"), spacing=(1.0, 1.0, 1.0)):
    """pred/gt: (3, X, Y, Z) bool. Returns {Dice_WT, HD95_WT, ..., gt_vox_ET, pred_vox_ET}."""
    out = {}
    for i, n in enumerate(names):
        p, g = pred_regions[i].astype(bool), gt_regions[i].astype(bool)
        out[f"Dice_{n}"] = dice(p, g)
        out[f"HD95_{n}"] = hd95(p, g, spacing)
        out[f"gt_vox_{n}"] = int(g.sum())
        out[f"pred_vox_{n}"] = int(p.sum())
    return out
