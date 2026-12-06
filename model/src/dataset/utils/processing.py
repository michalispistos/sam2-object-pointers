import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from monai.transforms import (
    Compose, 
    RandFlipd,
    RandRotated,
    RandZoomd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandAdjustContrastd,
    ScaleIntensityRanged,
    ScaleIntensityd,
    NormalizeIntensityd,
    Resized,
    ResizeWithPadOrCropd,
    ToTensor,
)

def get_medical_image_transforms(
        img_size,
        img_keys,
        label_key,
        intensity_clips=[],
        stats=[],
        apply_aug=False,
        resize_method="resize",
        z_norm="3d",
        visualise=False,
    ):
    """
     img_size: Target size for 2D axial slices
     img_keys: ["pet", "ct"]
     label_key: "label"
     intensity clips: Clip for intensity values (Ordered [PET,CT])
     stats: Normalisation statistic (mean/std) (Ordered [PET,CT]) - if None apply z-score normalisation per-image
     apply_aug: Whether to apply augmentations or not
     resize_method: resize or pad_crop
     visualise: if True perform RGB scaling (0-255) instead of normalisation (Only for visualisation purposes)

    """
    transforms = []

    for i, intensity_clip in enumerate(intensity_clips):
        if intensity_clip:
            transforms.append(
                ScaleIntensityRanged(
                    keys=img_keys[i],
                    a_min=intensity_clip[0],
                    a_max=intensity_clip[1],
                    b_min=intensity_clip[0],
                    b_max=intensity_clip[1],
                    clip=True,
                ),
            )

    if apply_aug:
        for img_key in img_keys:
            # Random augments for each image per modality
            transforms.extend([
                RandGaussianNoised(keys=img_key, prob=0.1, mean=0, std=0.1),
            ])
        transforms.extend([
            RandFlipd(keys=[*img_keys, label_key], prob=0.5, spatial_axis=None),
            RandRotated(keys=[*img_keys, label_key], prob=0.3, range_x=30 / 180 * np.pi, mode=("bilinear", "bilinear", "nearest"), keep_size=True),
            ])

    # Pad/Crop or Resize
    if resize_method == "pad_crop":
        transforms.append(
            ResizeWithPadOrCropd(keys=[*img_keys, label_key], spatial_size=img_size)
        )
    elif resize_method == "resize":
        transforms.append(
            Resized(
                keys=[*img_keys, label_key],
                spatial_size=img_size,
                mode=("bicubic", "bicubic", "nearest"),
            ),
        )
    elif resize_method is None:
        pass
    else:
        raise ValueError(f"Unknown resize method: {resize_method}!")

    if visualise:
        # Scale to 0-255 (per slice of 3D image)
        transforms.extend([
            ScaleIntensityd(
                keys=img_keys,
                minv=0.0,
                maxv=255.0,
                channel_wise=True,
            ),
        ])
    else:
        for i, stat in enumerate(stats):
            # Stat: (mean, std)
            if stat:
                transforms.append(
                    NormalizeIntensityd(
                        keys=img_keys[i],
                        subtrahend=stat[0], 
                        divisor=max(stat[1], 1e-8),
                        nonzero=True,
                    ),
                )
            else:
                transforms.append(
                    NormalizeIntensityd(
                        keys=img_keys[i],
                        nonzero=True, 
                        channel_wise=z_norm == "2d", # True for 2D z-score, False for 3D z-score
                    ),
                )
    transforms.append(
        ToTensor()
    )
    return Compose(transforms)


def get_natural_image_transforms(
        img_size,
        img_key,
        label_key,
        apply_aug=False,
        resize_method="resize",
        visualise=False,
    ):
    """Transforms for channel-first RGB images (0-255) and binary masks."""
    transforms = []

    if apply_aug:
        # Gentle brightness and contrast changes for RGB images only.
        transforms.extend([
            RandScaleIntensityd(keys=img_key, prob=0.2, factors=0.1),
            RandAdjustContrastd(keys=img_key, prob=0.2, gamma=(0.9, 1.1)),
        ])
        transforms.extend([
            RandFlipd(keys=[img_key, label_key], prob=0.5, spatial_axis=None),
            RandRotated(keys=[img_key, label_key], prob=0.3, range_x=30 / 180 * np.pi, mode=("bilinear", "nearest"), keep_size=True),
        ])

    # Pad/Crop or Resize
    if resize_method == "pad_crop":
        transforms.append(
            ResizeWithPadOrCropd(keys=[img_key, label_key], spatial_size=img_size)
        )
    elif resize_method == "resize":
        transforms.append(
            Resized(
                keys=[img_key, label_key],
                spatial_size=img_size,
                mode=("bilinear", "nearest"),
            ),
        )
    elif resize_method is None:
        pass
    else:
        raise ValueError(f"Unknown resize method: {resize_method}!")

    # Keep augmented RGB values in range and scale for ImageNet normalization.
    transforms.append(
        ScaleIntensityRanged(
            keys=img_key,
            a_min=0,
            a_max=255,
            b_min=0,
            b_max=255 if visualise else 1,
            clip=True,
        ),
    )
    if not visualise:
        transforms.append(
            NormalizeIntensityd(
                keys=img_key,
                subtrahend=(0.485, 0.456, 0.406),  # ImageNet RGB mean (0-1 scale)
                divisor=(0.229, 0.224, 0.225),  # ImageNet RGB standard deviation
                channel_wise=True,
            ),
        )
    transforms.append(
        ToTensor()
    )
    return Compose(transforms)

def get_voxel_spacing(img_path, spatial_index=None):
    """
    Load NIfTI image and return spacing
    """
    img_vol = nib.load(img_path)
    img_spacing = np.array(img_vol.header.get_zooms())
    if spatial_index:
        img_spacing = img_spacing[spatial_index]
    return tuple(img_spacing)

def set_voxel_spacing(img, img_spacing, target_spacing=(1, 1, 1), label=False):
    """
    Resample imgs to target voxel spacing
    Bilinear/trilinear interpolation is used for PET/CT scans
    Nearest-neighbor interpolation is used for segmentation masks
    """
    # 2D
    img_tensor = F.interpolate(
        input=torch.tensor(img[:, None, :, :]), # Channel dimension
        scale_factor=tuple([img_spacing[i] / target_spacing[i] for i in range(1, 3)]),
        mode="bilinear" if not label else "nearest",
    )
    # 3D
    img = (
        F.interpolate(
            input=img_tensor.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous(),
            scale_factor=(img_spacing[0] / target_spacing[0], 1, 1),
            mode="trilinear" if not label else "nearest",
        )
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )
    return img

def create_rgb(img1, img2, img3):
    """
    Combine imgs for RGB channels
    Needed for SAM2 who is expecting natural images as input
    Image shape: D1HW (grayscale)
    One image for each channel (D3HW)
    """
    if not all(img.shape[1] == 1 for img in [img1, img2, img3]):
        raise ValueError("All images should have a single channel (grayscale).")
    if not all(img.shape == img1.shape for img in [img2, img3]):
        raise ValueError("All images must have the same shape.")
    rgb_img = torch.cat((img1, img2, img3), dim=1)
    return rgb_img