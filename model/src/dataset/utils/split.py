"""Create saved dataset splits explicitly and load them for experiments."""

import argparse
import os
import pickle
import random

from sklearn.model_selection import KFold, StratifiedKFold


def load_split(data_dir, split="train", fold=0, in_fold=None, split_suffix="_final"):
    """Load sample paths from an outer or inner fold in a saved split."""
    path = os.path.join(data_dir, f"split{split_suffix}.pkl")
    with open(path, "rb") as split_file:
        split_dict = pickle.load(split_file)
    selected = split_dict["k_fold"][fold]
    if in_fold is not None:
        selected = selected["inner_k_fold"][in_fold]
    return selected[split]


def create_petct_split(data_dir, mod_dirs=("PET", "CT"), seg_dir="labels",
                 out_n_folds=5, in_n_folds=5, split_suffix="", seed=42, overwrite=False):
    """Save nested PET/CT folds with relative (PET, CT, mask) path tuples."""
    file_groups = []
    for subdir in (*mod_dirs, seg_dir):
        folder = os.path.join(data_dir, subdir)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Dataset subdirectory not found: {folder}")
        files = sorted(
            os.path.join(current_dir, filename)
            for current_dir, _, filenames in os.walk(folder)
            for filename in filenames if filename.endswith((".nii.gz", ".nii"))
        )
        by_subject = {}
        for path in files:
            # HECKTOR image filenames include modality suffixes.
            subject = os.path.relpath(path, folder).replace(os.sep, "/")
            subject = subject.removesuffix(".nii.gz").removesuffix(".nii")
            subject = subject.removesuffix("__PT").removesuffix("__CT")
            if subject in by_subject:
                raise ValueError(f"Duplicate subject {subject!r} in {folder}")
            by_subject[subject] = os.path.relpath(path, data_dir).replace(os.sep, "/")
        file_groups.append(by_subject)
    subjects = set(file_groups[0])
    if not subjects or any(set(files) != subjects for files in file_groups):
        raise ValueError("Image and mask directories must contain matching subject identifiers")
    samples = [tuple(files[subject] for files in file_groups) for subject in sorted(subjects)]

    split_dict = {"k_fold": {}}
    outer_kf = KFold(n_splits=out_n_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(outer_kf.split(samples)):
        train_samples = [samples[i] for i in train_idx]
        split_dict["k_fold"][fold] = {
            "train": train_samples,
            "test": [samples[i] for i in test_idx],
            "inner_k_fold": {},
        }
        inner_kf = KFold(n_splits=in_n_folds, shuffle=True, random_state=seed)
        for inner_fold, (inner_train_idx, val_idx) in enumerate(inner_kf.split(train_samples)):
            split_dict["k_fold"][fold]["inner_k_fold"][inner_fold] = {
                "train": [train_samples[i] for i in inner_train_idx],
                "val": [train_samples[i] for i in val_idx],
            }

    path = os.path.join(data_dir, f"split{split_suffix}.pkl")
    with open(path, "wb" if overwrite else "xb") as split_file:
        pickle.dump(split_dict, split_file)
    return path


def create_natural_image_split(data_dir, img_dir="images", seg_dir="labels",
                               out_n_folds=5, in_n_folds=5, split_suffix="", seed=42, overwrite=False,
                               num_classes=None):
    """Save image-level nested folds stratified by category for a prepared 2D dataset."""
    image_dir = os.path.join(data_dir, img_dir)
    class_names = sorted(name for name in os.listdir(image_dir)
                         if os.path.isdir(os.path.join(image_dir, name)))
    if not class_names:
        raise ValueError(f"No category folders found in {image_dir}")
    if num_classes is not None:
        if not 1 <= num_classes <= len(class_names):
            raise ValueError(f"num_classes must be between 1 and {len(class_names)}")
        random.Random(seed).shuffle(class_names)
        class_names = sorted(class_names[:num_classes])

    samples = []
    labels = []
    for class_name in class_names:
        folder = os.path.join(image_dir, class_name)
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            mask_name = os.path.splitext(filename)[0] + ".png"
            mask = os.path.join(data_dir, seg_dir, class_name, mask_name)
            if not os.path.isfile(mask):
                raise FileNotFoundError(f"Missing mask: {mask}")
            samples.append((os.path.join(img_dir, class_name, filename).replace(os.sep, "/"),
                            os.path.join(seg_dir, class_name, mask_name).replace(os.sep, "/")))
            labels.append(class_name)

    split_dict = {"k_fold": {}}
    outer_kf = StratifiedKFold(n_splits=out_n_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(outer_kf.split(samples, labels)):
        train_samples = [samples[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        split_dict["k_fold"][fold] = {
            "train": train_samples,
            "test": [samples[i] for i in test_idx],
            "inner_k_fold": {},
        }
        inner_kf = StratifiedKFold(n_splits=in_n_folds, shuffle=True, random_state=seed)
        for inner_fold, (inner_train_idx, val_idx) in enumerate(inner_kf.split(train_samples, train_labels)):
            split_dict["k_fold"][fold]["inner_k_fold"][inner_fold] = {
                "train": [train_samples[i] for i in inner_train_idx],
                "val": [train_samples[i] for i in val_idx],
            }

    path = os.path.join(data_dir, f"split{split_suffix}.pkl")
    with open(path, "wb" if overwrite else "xb") as split_file:
        pickle.dump(split_dict, split_file)
    return path


def main():
    parser = argparse.ArgumentParser(description="Create a saved dataset split manifest.")
    parser.add_argument("--dataset_type", default="petct", choices=["petct", "natural2d"])
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--img_dir", default="images")
    parser.add_argument("--mod_dirs", nargs="+", default=["PET", "CT"])
    parser.add_argument("--seg_dir", default="labels")
    parser.add_argument("--out_n_folds", type=int, default=5)
    parser.add_argument("--in_n_folds", type=int, default=5)
    parser.add_argument("--split_suffix", default="_final", help="Save split<SUFFIX>.pkl.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for split creation only.")
    parser.add_argument("--num_classes", type=int, default=None, help="For natural2d, randomly choose N classes.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing split manifest.")
    args = parser.parse_args()
    if args.dataset_type == "natural2d":
        path = create_natural_image_split(
            data_dir=args.data_dir,
            img_dir=args.img_dir,
            seg_dir=args.seg_dir,
            out_n_folds=args.out_n_folds,
            in_n_folds=args.in_n_folds,
            split_suffix=args.split_suffix,
            seed=args.seed,
            overwrite=args.overwrite,
            num_classes=args.num_classes,
        )
    else:
        if args.num_classes is not None:
            parser.error("--num_classes is only supported for --dataset_type natural2d")
        path = create_petct_split(
            data_dir=args.data_dir,
            mod_dirs=args.mod_dirs,
            seg_dir=args.seg_dir,
            out_n_folds=args.out_n_folds,
            in_n_folds=args.in_n_folds,
            split_suffix=args.split_suffix,
            seed=args.seed,
            overwrite=args.overwrite,
        )
    print(f"Saved split manifest to {path}")


if __name__ == "__main__":
    main()
