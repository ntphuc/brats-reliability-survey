"""Model zoo (MONAI). nnU-Net is trained through nnunetv2 directly (see slurm/train_nnunet.slurm)."""
import inspect


def build_model(name, dropout=0.1, in_channels=4, out_channels=3):
    if name == "segresnet":
        from monai.networks.nets import SegResNet
        return SegResNet(spatial_dims=3, init_filters=32, in_channels=in_channels, out_channels=out_channels,
                         dropout_prob=dropout, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))
    if name == "swinunetr":
        from monai.networks.nets import SwinUNETR
        kw = dict(in_channels=in_channels, out_channels=out_channels, feature_size=48, drop_rate=dropout,
                  attn_drop_rate=0.0, dropout_path_rate=0.0, use_checkpoint=True, spatial_dims=3)
        if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:  # older MONAI
            kw["img_size"] = (128, 128, 128)
        return SwinUNETR(**kw)
    raise ValueError(f"unknown model {name}")


def n_params(model):
    return sum(p.numel() for p in model.parameters())
