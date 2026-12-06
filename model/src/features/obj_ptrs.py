import torch
import os
import numpy as np
from ..modeling.model import Model, load_model_weights
from ..modeling.probe import fit_cls_probe
from ..setup import setup_env
from ..dataset.datasets import load_dataset
from ..utils.prompting import create_bboxs


def select_tumour_pointers(obj_ptr, pred, seg, use_gt=False):
    """Select tumour-slice pointers, falling back to GT for an empty prediction."""
    obj_ptr = obj_ptr.reshape(obj_ptr.shape[0], obj_ptr.shape[-1])
    obj_msk = seg if use_gt else pred.reshape(pred.shape[0], *pred.shape[-2:])
    obj_present = (obj_msk > 0).any(dim=(1, 2))
    if not obj_present.any():
        obj_present = (seg > 0).any(dim=(1, 2))
    return obj_ptr[obj_present.to(obj_ptr.device), :]


def get_obj_ptrs(args, model, split="test", use_gt=False, device="cuda"):
    """
    Return array of object pointers for each tumour along with its label
    """
    batch_size = 1
    loader = load_dataset(
        data_key=args.data_key,
        data_dir=args.data_dir,
        split=split,
        fold=args.fold,
        in_fold=None if split == "test" else 0,
        img_size=model.image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        stack_mod=not args.dual_encoders,
        visualise=False,
        resize_method=args.resize_method,
        z_norm=args.z_norm,
        split_suffix=args.split_suffix,
        apply_aug=False,
        shuffle=False,
    )
    print("Creating prompt boxes...")
    prompts = create_bboxs(
        loader=loader,
        batch_size=batch_size,
        bbox_noise=args.bbox_noise,
        num_prompts=args.num_prompts,
        prompt_slice_selection=args.prompt_slice_selection,
        seed=args.seed,
    )

    obj_ptrs = []
    cls_labels = []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            imgs = batch["data"].to(device)
            segs = batch["label"].to(device)

            print(f"Passing sample {i + 1}/{len(loader)}...")
            seg = segs[0]
            if not ((seg > 0).any(dim=(1,2))).any():
                print("Skipping sample due to empty segmentation!")
                continue

            if prompts is not None:
                prompt = prompts[i]
                slice_idxs = prompt["slice_idxs"]
                bboxs = prompt["bboxs"]
                points = prompt["points"]
                labels = prompt["labels"]
            else:
                slice_idxs = points = labels = bboxs = []
            if len(slice_idxs) == 0:
                print("Skipping sample due to no prompts!")
                continue
            with torch.cuda.amp.autocast(enabled=args.amp_enabled, dtype=torch.bfloat16):
                img = imgs[0]
                _, pred, _, _, obj_ptr = model(
                    img=img,
                    prompt_idxs=slice_idxs,
                    points=points,
                    labels=labels,
                    boxs=bboxs,
                )

                if use_gt:
                    print("Using ground truth masks...")
                else:
                    print("Using predicted masks...")
                obj_ptr = select_tumour_pointers(obj_ptr, pred, seg, use_gt=use_gt)

                obj_ptrs.append(obj_ptr)
                cls_labels.append(int(batch["cls_label"][0].numpy()))

    cls_labels = np.array(cls_labels)
    return obj_ptrs, cls_labels
    
def save_obj_ptrs_splits(args, use_gt=False, save_path="../outputs/features/obj_ptrs", device="cuda"):
    model = Model(
        args.sam_cfg,
        sam_checkpoint=args.sam_ckpt,
        device=device,
        mode="eval",
        use_adapters=args.use_adapters,
        adapter_freq=args.adapter_freq,
        adapter_dim=args.adapter_dim,
        bidir_prop=args.bidir_prop,
        reset_bi=args.reset_bi,
        ft_modules=args.ft_modules,
        multi_gpus=args.multi_gpus,
        forward_backbone_per_slice=args.forward_backbone_per_slice,
        dual_encoders=args.dual_encoders,
        segment=True,
        classify=False,
    )
    if args.model_ckpt_path:
        ckpt = load_model_weights(args.model_ckpt_path, device)
        model.load_state_dict(ckpt, strict=False)
    model.eval()

    save_path = os.path.join(save_path, f"f{args.fold}")
    os.makedirs(save_path, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"Loading {split} dataset...")
        X, y = get_obj_ptrs(args, model, split=split, use_gt=use_gt, device=device)
        X_all = np.empty(len(X), dtype=object)
        X_all[:] = [sample.detach().float().cpu().numpy() for sample in X]
        np.save(os.path.join(save_path, f"X_{split}.npy"), X_all, allow_pickle=True)
        np.save(os.path.join(save_path, f"y_{split}.npy"), y)

def remove_empty(X, y):
    keep = np.array([x.shape[0] > 0 for x in X])
    print(f"Removed indices: {np.where(~keep)[0]}")
    X = X[keep]
    y = y[keep]
    return X, y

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

    # Filter out empty pointers
    print("Filtering training set...")
    X_train, y_train = remove_empty(X_train, y_train)
    print("Filtering test set...")
    X_test, y_test = remove_empty(X_test, y_test)
    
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
            seed=seed)
    print("CLS results:", results)
    return results["auc"]

def main():
    def add_arguments(parser):
        parser.add_argument("--save_obj_ptr_path", default="../outputs/features/obj_ptrs", type=str)
        parser.add_argument("--save_obj_ptr_splits", default=True,
                            type=lambda value: value.lower() in ["true", "1", "yes"],
                            help="Extract and save features; false reuses saved splits.")

    args, device = setup_env(add_arguments)
    if args.save_obj_ptr_splits:
        save_obj_ptrs_splits(args, save_path=args.save_obj_ptr_path, device=device)
    fold_path = os.path.join(args.save_obj_ptr_path, f"f{args.fold}")
    X_train = np.load(os.path.join(fold_path, "X_train.npy"), allow_pickle=True)
    y_train = np.load(os.path.join(fold_path, "y_train.npy"))
    X_test = np.load(os.path.join(fold_path, "X_test.npy"), allow_pickle=True)
    y_test = np.load(os.path.join(fold_path, "y_test.npy"))
    train_test_model(X_train, y_train, X_test, y_test,
                     num_classes=args.num_cls_classes, device=device, seed=args.seed)

if __name__ == "__main__":
    main()
