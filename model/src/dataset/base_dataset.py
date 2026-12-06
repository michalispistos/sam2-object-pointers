import os
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils.format_converter import nii2npy, img2npy
from .utils.processing import get_medical_image_transforms, get_natural_image_transforms, get_voxel_spacing, set_voxel_spacing, create_rgb

class PETCTDataset(Dataset):
    """
    Expects 3D NIfTI data
    """
    def __init__(
            self,
            mod_img_files,
            seg_files,
            apply_aug=False,
            img_size=128,
            stack_mod=True,
            visualise=False,
            resize_method="resize",
            z_norm="3d",
        ):
        """
        mod_img_files: [[PET,CT]] - Images should already be aligned
        seg_files: [SEG]
        apply_aug: Whether to apply augmentations or not
        img_size: Target image size
        stack_mod: Whether to stack modalities as a single input or pass as two separate inputs (dual branch encoder)
        visualise: Whether data will be used for visualisation purposes (normally False - for training or inference)
        resize_method: Resize or pad_crop
        """
        self.mod_img_files = mod_img_files
        self.seg_files = seg_files
        self.apply_aug = apply_aug
        self.img_size = img_size
        self.stack_mod = stack_mod
        self.visualise = visualise
        self.resize_method = resize_method
        self.z_norm = z_norm
        self.spatial_index = self.target_spacing = self.rgb_index = self.class_2_idx = None
        self.intensity_clips = self.stats = []
    
        self._set_dataset_stat()

    def get_all_cls_labels(self):
        all_labels = []
        for seg_file in self.seg_files:
            all_labels.append(self._get_cls_label(seg_file))
        return all_labels

    def get_target_spacing(self):
        return self.target_spacing
    
    def get_cls_class(self, int_label):
        for class_name, label in self.class_2_idx.items():
            if int_label == label:
                return class_name
    
    def _set_dataset_stat(self):
        """
        Method specific to each dataset
        Please define in datasets.py for your own dataset
        """
        pass
    
    def _get_cls_label(self, seg_file):
        """
        Assume cls label name is in the seg_file path
        """
        for class_name, label in self.class_2_idx.items():
            if class_name in seg_file:
                return label
        return -1 # Not found

    def __len__(self):
        return len(self.mod_img_files)
    
    def __getitem__(self, idx):
        pet_file = self.mod_img_files[idx][0]
        ct_file = self.mod_img_files[idx][1]
        seg_file = self.seg_files[idx]

        # Load NIfTI files to npy
        pet_img = nii2npy(pet_file, self.spatial_index)
        ct_img = nii2npy(ct_file, self.spatial_index)
        seg = nii2npy(seg_file, self.spatial_index)

        # Resample to target spacing
        og_shape = pet_img.shape
        og_spacing = get_voxel_spacing(pet_file, self.spatial_index)
        pet_img = set_voxel_spacing(pet_img, og_spacing, self.target_spacing, label=False)
        ct_img = set_voxel_spacing(ct_img, og_spacing, self.target_spacing, label=False)
        seg = set_voxel_spacing(seg, og_spacing, self.target_spacing, label=True)
        resampled_shape = pet_img.shape

        #Transform
        img_keys = ["pet", "ct"]
        label_key = "label"
        trans_pre_dict = {
            "pet": pet_img,
            "ct": ct_img,
            "label": seg,
        }
        transforms = get_medical_image_transforms(
            img_size=(self.img_size, self.img_size),
            img_keys=img_keys,
            label_key=label_key,
            intensity_clips=self.intensity_clips, 
            stats=self.stats,
            apply_aug=self.apply_aug,
            resize_method=self.resize_method,
            z_norm=self.z_norm,
            visualise=self.visualise,
        )

        # Store new spacings
        if self.resize_method == "pad_crop" or self.resize_method is None:
            new_spacing = self.target_spacing
        elif self.resize_method == "resize":
            new_spacing = (self.target_spacing[0], self.target_spacing[1]*resampled_shape[1]/self.img_size, self.target_spacing[2]*resampled_shape[2]/self.img_size)
        else:
            raise ValueError(f"Unknown resize method: {self.resize_method}!")
  
        trans_post_dict = transforms(trans_pre_dict)
        pet_img = trans_post_dict[img_keys[0]]
        ct_img = trans_post_dict[img_keys[1]]
        label = trans_post_dict[label_key]

        # Convert to RGB to follow SAM2 input format
        if self.stack_mod:
            data = torch.stack([pet_img, ct_img])
            data = create_rgb(*[data[i].unsqueeze(1) for i in self.rgb_index])
        else:
            # Separate rgb for each modality
            pet_rgb = create_rgb(*[pet_img.unsqueeze(1)]*3)
            ct_rgb = create_rgb(*[ct_img.unsqueeze(1)]*3)
            data = torch.stack([pet_rgb, ct_rgb])

        # Classification label (if applicable)
        cls_label = torch.tensor(self._get_cls_label(seg_file))

        return {
            "data": data,
            "label": label,
            "original_shape": og_shape,
            "original_spacing": og_spacing,
            "new_spacing": new_spacing,
            "cls_label": cls_label,
        }


class NaturalImageDataset(Dataset):
    """2D RGB images"""

    def __init__(
            self,
            img_files,
            seg_files,
            apply_aug=False,
            img_size=128,
            visualise=False,
            resize_method="resize",
        ):
        """
        img_files: RGB image paths
        seg_files: Corresponding segmentation paths
        apply_aug: Whether to apply paired image and mask augmentation
        img_size: Target image size
        visualise: Return RGB values in 0-255 instead of normalized inputs
        resize_method: Resize or pad_crop
        """
        self.img_files = img_files
        self.seg_files = seg_files
        self.apply_aug = apply_aug
        self.img_size = img_size
        self.visualise = visualise
        self.resize_method = resize_method
        self.class_2_idx = None

        self._set_dataset_stat()

    def get_all_cls_labels(self):
        all_labels = []
        for seg_file in self.seg_files:
            all_labels.append(self._get_cls_label(seg_file))
        return all_labels

    def get_cls_class(self, int_label):
        for class_name, label in self.class_2_idx.items():
            if int_label == label:
                return class_name

    def _set_dataset_stat(self):
        """Define dataset-specific settings in datasets.py."""
        pass

    def _get_cls_label(self, seg_file):
        """Use the exact category folder name to look up the class label."""
        return self.class_2_idx.get(os.path.basename(os.path.dirname(seg_file)), -1)

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_file = self.img_files[idx]
        seg_file = self.seg_files[idx]

        # Load image files to npy
        img = img2npy(img_file, mode="RGB").astype(np.float32).transpose(2, 0, 1)
        seg = (img2npy(seg_file) > 0).astype(np.float32)[None]
        og_shape = (1, *img.shape[-2:])
        og_spacing = (1.0, 1.0, 1.0)  # Placeholder

        # Transform
        img_key = "image"
        label_key = "label"
        trans_pre_dict = {
            "image": img,
            "label": seg,
        }
        transforms = get_natural_image_transforms(
            img_size=(self.img_size, self.img_size),
            img_key=img_key,
            label_key=label_key,
            apply_aug=self.apply_aug,
            resize_method=self.resize_method,
            visualise=self.visualise,
        )

        # Store new spacings
        if self.resize_method == "pad_crop" or self.resize_method is None:
            new_spacing = og_spacing
        elif self.resize_method == "resize":
            new_spacing = (1.0, og_shape[1] / self.img_size, og_shape[2] / self.img_size)
        else:
            raise ValueError(f"Unknown resize method: {self.resize_method}!")

        trans_post_dict = transforms(trans_pre_dict)
        img = trans_post_dict[img_key]
        label = trans_post_dict[label_key]

        # Use the same frame dimension as PET/CT volumes.
        data = img.unsqueeze(0)  # [1, 3, H, W]
        cls_label = torch.tensor(self._get_cls_label(seg_file))

        return {
            "data": data,
            "label": label,
            "original_shape": og_shape,
            "original_spacing": og_spacing,
            "new_spacing": new_spacing,
            "cls_label": cls_label,
        }
