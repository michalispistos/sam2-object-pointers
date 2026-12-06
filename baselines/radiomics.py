import torch
import os
import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from model.src.dataset.datasets import load_dataset
from model.src.modeling.probe import fit_cls_probe
from model.src.setup import setup_env


def extract_radio(pet_img, ct_img, mask):
    """Extract combined PET/CT radiomics features."""
    radio_extractor = featureextractor.RadiomicsFeatureExtractor()
    if pet_img is not None:
        pet_features = radio_extractor.execute(pet_img, mask)
        # Remove diagnostics
        pet_features = {
            feature_name: feature_value
            for feature_name, feature_value in pet_features.items()
            if "diagnostics" not in feature_name
        }
    if ct_img is not None:
        ct_features = radio_extractor.execute(ct_img, mask)
        # Remove diagnostics
        ct_features = {
            feature_name: feature_value
            for feature_name, feature_value in ct_features.items()
            if "diagnostics" not in feature_name
        }
    # Combine into a single vector
    combined_feats = pet_features.copy()
    for key, value in ct_features.items():
        if "shape" in key:  # Same for both modalities
            combined_feats[key + "_both"] = combined_feats.pop(key)
        else:
            combined_feats[key + "_pet"] = combined_feats.pop(key)
            combined_feats[key + "_ct"] = value
    combined_arr = np.array(list(combined_feats.values()), dtype=np.float32)
    return combined_arr


def get_radiomics(args, split="test", img_size=128):
    """
    Return radiomics features and tumour labels.
    """
    batch_size = 1
    loader = load_dataset(
        data_key=args.data_key,
        data_dir=args.data_dir,
        split=split,
        fold=args.fold,
        in_fold=None if split == "test" else 0,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        stack_mod=False,
        visualise=False,
        resize_method=args.resize_method,
        z_norm=args.z_norm,
        split_suffix=args.split_suffix,
        apply_aug=False,
        shuffle=False,
    )

    rad_feats = []
    cls_labels = []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            imgs = batch["data"]
            segs = batch["label"]
            spacings = batch["new_spacing"]

            print(f"Passing sample {i + 1}/{len(loader)}...")
            seg = segs[0]
            if not ((seg > 0).any(dim=(1,2))).any():
                print("Skipping sample due to empty segmentation!")
                continue

            img = imgs[0]
            spacing = spacings[0][::-1] # Reverse needed for SITK
            pet_img = sitk.GetImageFromArray(img[0,:,0])
            pet_img.SetSpacing(spacing)
            ct_img = sitk.GetImageFromArray(img[1,:,0])
            ct_img.SetSpacing(spacing)
            mask = sitk.GetImageFromArray(seg)
            mask.SetSpacing(spacing)
            rad_feat = extract_radio(pet_img, ct_img, mask)
            rad_feats.append(rad_feat)
            cls_labels.append(int(batch["cls_label"][0].numpy()))
    rad_feats = np.array(rad_feats)
    cls_labels = np.array(cls_labels)
    return rad_feats, cls_labels
    
def save_radiomics_splits(args, save_path="outputs/features/radiomics"):
    save_path = os.path.join(save_path, f"f{args.fold}")
    os.makedirs(save_path, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"Loading {split} dataset...")
        X, y = get_radiomics(args, split=split)
        np.save(os.path.join(save_path, f"X_{split}.npy"), X)
        np.save(os.path.join(save_path, f"y_{split}.npy"), y)

def train_test_model(
        X_train, 
        y_train, 
        X_test, 
        y_test, 
        num_classes=3,
        batch_size=8,
        lr=1e-2,
        weight_decay=1e-4,
        epochs=200,
        p_drop=0.0,
        device="cuda",
        seed=1024):  

    results, _ = fit_cls_probe(
        X_train, 
        y_train, 
        X_test, 
        y_test, 
        num_classes=num_classes, 
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        p_drop=p_drop,
        device=device,
        seed=seed,
    )
    print("CLS results:", results)
    return results["auc"]

def main():
    def add_arguments(parser):
        parser.add_argument("--save_radio_path", default="outputs/features/radiomics", type=str)
        parser.add_argument("--save_radio_splits", default=True,
                            type=lambda value: value.lower() in ["true", "1", "yes"],
                            help="Extract and save features; false reuses saved splits.")

    args, device = setup_env(add_arguments)
    if args.save_radio_splits:
        save_radiomics_splits(args, save_path=args.save_radio_path)
    fold_path = os.path.join(args.save_radio_path, f"f{args.fold}")
    X_train = np.load(os.path.join(fold_path, "X_train.npy"))
    y_train = np.load(os.path.join(fold_path, "y_train.npy"))
    X_test = np.load(os.path.join(fold_path, "X_test.npy"))
    y_test = np.load(os.path.join(fold_path, "y_test.npy"))
    train_test_model(X_train, y_train, X_test, y_test,
                     num_classes=args.num_cls_classes, device=device, seed=args.seed)

if __name__ == "__main__":
    main()
