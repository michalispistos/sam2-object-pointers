import argparse
import os
import numpy as np
from ..modeling.probe import fit_cls_probe
from ..utils.randomness import set_seed


def combine_representations(obj_ptrs, ptr_labels, radiomics):
    # Average pointers across tumour slices to get one vector per sample.
    obj_ptrs = np.stack([ptr.mean(axis=0) for ptr in obj_ptrs])
    return np.concatenate([obj_ptrs, radiomics], axis=1), ptr_labels

def save_combined_splits(obj_ptr_dir, radiomics_dir, fold, save_path="../outputs/features/combo"):
    fold_path = os.path.join(save_path, f"f{fold}")
    os.makedirs(fold_path, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"Loading {split} dataset...")
        ptr_path = os.path.join(obj_ptr_dir, f"f{fold}")
        radio_path = os.path.join(radiomics_dir, f"f{fold}")
        obj_ptrs = np.load(os.path.join(ptr_path, f"X_{split}.npy"), allow_pickle=True)
        ptr_labels = np.load(os.path.join(ptr_path, f"y_{split}.npy"))
        radiomics = np.load(os.path.join(radio_path, f"X_{split}.npy"))

        X, y = combine_representations(obj_ptrs, ptr_labels, radiomics)
        np.save(os.path.join(fold_path, f"X_{split}.npy"), X)
        np.save(os.path.join(fold_path, f"y_{split}.npy"), y)

    return fold_path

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_ptr_dir", default="../outputs/features/obj_ptrs", type=str)
    parser.add_argument("--radiomics_dir", default="../outputs/features/radiomics", type=str)
    parser.add_argument("--save_path", default="../outputs/features/combo", type=str)
    parser.add_argument("--fold", default=0, type=int)
    parser.add_argument("--num_classes", default=3, type=int)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--seed", default=1024, type=int)
    args = parser.parse_args()
    set_seed(args.seed)

    # Comment out if already saved
    fold_path = save_combined_splits(
        args.obj_ptr_dir,
        args.radiomics_dir,
        fold=args.fold,
        save_path=args.save_path,
    )
    X_train = np.load(os.path.join(fold_path, "X_train.npy"))
    y_train = np.load(os.path.join(fold_path, "y_train.npy"))
    X_test = np.load(os.path.join(fold_path, "X_test.npy"))
    y_test = np.load(os.path.join(fold_path, "y_test.npy"))
    train_test_model(
        X_train,
        y_train,
        X_test,
        y_test,
        num_classes=args.num_classes,
        device=args.device,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
