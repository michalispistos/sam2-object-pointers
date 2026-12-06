"""Dataset definitions, normalization statistics, and data loaders."""

import os
from functools import partial
import torch
from torch.utils.data import DataLoader
from .base_dataset import PETCTDataset, NaturalImageDataset
from .utils.split import load_split

# Stats based on train set of final split
class AutoPETf0(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.197, 32.679), (-813.675, 527.158)] 
        self.stats = [(5.968, 5.184), (15.769, 202.726)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETf1(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.237, 32.648), (-810.069, 543.874)] 
        self.stats = [(6.315, 5.259), (24.235, 196.022)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETf2(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.220, 30.213), (-805.168, 542.049)] 
        self.stats = [(6.208, 4.871), (24.590, 191.241)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETf3(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.237, 30.154), (-811.309, 440.787)] 
        self.stats = [(6.289, 5.004), (19.252, 185.251)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETf4(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.245, 32.829), (-809.980, 544.664)] 
        self.stats = [(6.213, 5.179), (20.237, 199.302)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETZNormf0(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.197, 32.679), (-813.675, 527.158)] 
        self.stats = [None, (15.769, 202.726)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETZNormf1(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.237, 32.648), (-810.069, 543.874)] 
        self.stats = [None, (24.235, 196.022)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETZNormf2(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.220, 30.213), (-805.168, 542.049)] 
        self.stats = [None, (24.590, 191.241)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETZNormf3(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.237, 30.154), (-811.309, 440.787)] 
        self.stats = [None, (19.252, 185.251)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

class AutoPETZNormf4(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.245, 32.829), (-809.980, 544.664)] 
        self.stats = [None, (20.237, 199.302)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "LUNG_CANCER": 0,
            "MELANOMA": 1,
            "LYMPHOMA": 2,
        }

# Stats based on train set of 60/20/20 split
class HECKTORf0(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.639, 29.488), (-174.658, 168.929)] 
        self.stats = [(8.930, 5.050), (40.975, 50.694)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "NEGATIVE": 0,
            "POSITIVE": 1,
        }

class HECKTORf1(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.470, 22.080), (-144.647, 179.423)] 
        self.stats = [(8.089, 4.092), (42.067, 46.623)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "NEGATIVE": 0,
            "POSITIVE": 1,
        }

class HECKTORf2(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.657, 28.255), (-178.403, 177.426)] 
        self.stats = [(8.785, 4.818), (40.962, 49.481)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "NEGATIVE": 0,
            "POSITIVE": 1,
        }

class HECKTORf3(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.605, 27.803), (-157.464, 179.635)] 
        self.stats = [(9.085, 4.874), (41.754, 43.600)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "NEGATIVE": 0,
            "POSITIVE": 1,
        }

class HECKTORf4(PETCTDataset):
    def _set_dataset_stat(self):
        self.intensity_clips = [(1.831, 27.086), (-148.924, 174.582)] 
        self.stats = [(8.796, 4.762), (41.868, 46.764)]
        self.target_spacing = (3.0, 2.0, 2.0)
        self.spatial_index = [2, 1, 0]
        self.rgb_index = [0, 1, 1]
        self.class_2_idx = {
            "NEGATIVE": 0,
            "POSITIVE": 1,
        }


class FewShotNaturalImageDataset(NaturalImageDataset):
    def _set_dataset_stat(self):
        class_names = sorted({os.path.basename(os.path.dirname(path)) for path in self.img_files})
        self.class_2_idx = {class_name: idx for idx, class_name in enumerate(class_names)}


# autopet_* keys refer to FDG-PET-CT-Lesions; hecktor_* keys refer to HECKTOR.
DATASET_DICT = {
    "autopet_f0": AutoPETf0,
    "autopet_f1": AutoPETf1,
    "autopet_f2": AutoPETf2,
    "autopet_f3": AutoPETf3,
    "autopet_f4": AutoPETf4,
    "autopet_z_f0": AutoPETZNormf0,
    "autopet_z_f1": AutoPETZNormf1,
    "autopet_z_f2": AutoPETZNormf2,
    "autopet_z_f3": AutoPETZNormf3,
    "autopet_z_f4": AutoPETZNormf4,
    "hecktor_f0": HECKTORf0,
    "hecktor_f1": HECKTORf1,
    "hecktor_f2": HECKTORf2,
    "hecktor_f3": HECKTORf3,
    "hecktor_f4": HECKTORf4,
    "fewshot": FewShotNaturalImageDataset,
}


def load_dataset(
    data_key,
    data_dir,
    split="train",
    fold=0,
    in_fold=None,
    img_size=512,
    batch_size=1,
    num_workers=1,
    stack_mod=True,
    visualise=False,
    resize_method="resize",
    z_norm="3d",
    split_suffix="",
    apply_aug=None,
    shuffle=None,
):
    """Load a saved split and build a PET/CT or natural-image data loader."""
    if not data_dir:
        raise ValueError("Unspecified data directory.")

    samples = load_split(data_dir, split, fold, in_fold, split_suffix)
    dataset_class = DATASET_DICT[data_key]
    seg_files = [os.path.join(data_dir, sample[-1].lstrip('/')) for sample in samples]

    if apply_aug is None:
        apply_aug = split == "train"
    if shuffle is None:
        shuffle = split == "train"

    dataset_args = {
        "seg_files": seg_files,
        "apply_aug": apply_aug,
        "img_size": img_size,
        "visualise": visualise,
        "resize_method": resize_method,
    }
    if issubclass(dataset_class, PETCTDataset):
        dataset_args["mod_img_files"] = [
            [os.path.join(data_dir, pet.lstrip('/')), os.path.join(data_dir, ct.lstrip('/'))]
            for pet, ct, _ in samples
        ]
        dataset_args["stack_mod"] = stack_mod
        dataset_args["z_norm"] = z_norm
    else:
        dataset_args["img_files"] = [os.path.join(data_dir, img.lstrip('/')) for img, _ in samples]
        stack_mod = True

    dataset = dataset_class(**dataset_args)
    loader = get_loader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        stack_mod=stack_mod,
    )
    return loader


def get_loader(dataset, batch_size=1, shuffle=False, num_workers=1, stack_mod=True):
    """Build a loader using the common frame/volume batch format."""
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=True, collate_fn=partial(collate_samples, stack_mod=stack_mod),
    )


def collate_samples(batch, stack_mod=True):
    """
    Pad depth across samples within same batch
    """
    if stack_mod:
        max_depth = max(sample["data"].shape[0] for sample in batch)
    else:
        max_depth = max(sample["data"][0].shape[0] for sample in batch)

    padded_imgs = []
    padded_labels = []
    og_shapes = []
    og_spacings = []
    new_spacings = []
    cls_labels = []
    for sample in batch:
        imgs = sample["data"]
        label = sample["label"]
        og_shapes.append(sample["original_shape"])
        og_spacings.append(sample["original_spacing"])
        new_spacings.append(sample["new_spacing"])
        cls_labels.append(sample["cls_label"])
        if stack_mod:
            depth = imgs.shape[0]
        else:
            depth = imgs[0].shape[0]
        if depth < max_depth:
            padding_img = (0, 0, 0, 0, 0, 0, 0, max_depth - depth)
            if stack_mod:
                imgs_pad = torch.nn.functional.pad(imgs, padding_img)
            else:
                imgs_pad = torch.stack([torch.nn.functional.pad(mod, padding_img) for mod in imgs])
            padded_imgs.append(imgs_pad)

            padding_label = (0, 0, 0, 0, 0, max_depth - depth)
            label_pad = torch.nn.functional.pad(label, padding_label)
            padded_labels.append(label_pad)
        elif depth == max_depth:
            padded_imgs.append(imgs)
            padded_labels.append(label)
        else:
            raise ValueError("Depth can't be more than max depth!")

    return {
        "data": torch.stack(padded_imgs),
        "label": torch.stack(padded_labels),
        "original_shape":  og_shapes,
        "original_spacing": og_spacings,
        "new_spacing": new_spacings,
        "cls_label": torch.stack(cls_labels)
    }
