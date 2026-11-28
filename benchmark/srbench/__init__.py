"""srbench — reliability benchmark for brain-tumour MRI segmentation (BraTS)."""
MODS = ("t1n", "t1c", "t2w", "t2f")          # channel order everywhere (= nnU-Net _0000.._0003)
REGIONS = ("WT", "TC", "ET")                  # sigmoid output channels
# BraTS 2023 labels: 1 = NCR, 2 = ED (SNFH), 3 = ET
