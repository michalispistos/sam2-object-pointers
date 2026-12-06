import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ..modeling.model import Model, load_model_weights
from ..dataset.datasets import load_dataset
from ..setup import setup_env
from ..utils.prompting import generate_bbox, get_eq_split_obj_slices, get_random_split_obj_slices
from ..utils.plotting import show_mask


def show_attn_overlay(img, attn_map, mask, sample_n, slc_n, cls_label):
    img = img.detach().cpu().permute(1, 2, 0).float().numpy().astype(np.uint8)

    attn = attn_map.detach().float()[None, None]
    attn = F.interpolate(
        attn,
        size=img.shape[:2],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    attn = attn - attn.min()
    attn = attn / (attn.max() - attn.min() + 1e-8)

    attn = attn.cpu().numpy()

    _, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(img, cmap="gray")
    axs[0].set_title("image")
    axs[0].axis("off")
    show_mask(mask, axs[0], show_contour=True)
    
    axs[1].imshow(attn, cmap="viridis")
    axs[1].set_title("attention")
    axs[1].axis("off")

    axs[2].imshow(img, cmap="gray")
    axs[2].imshow(attn, cmap="viridis", alpha=0.45)
    axs[2].set_title(f"Sample {sample_n} - Slice {slc_n} with label: {cls_label}")
    axs[2].axis("off")
    show_mask(mask, axs[2], show_contour=True)

    plt.tight_layout()
    plt.show()

def display_ptr_attention_map(args, ckpt, sample_n=0, split="test", use_gt=True, mod_idx=1, show_middle_slc=True, device="cuda"):
    """
    mod_idx: 0 for pet, 1 for ct
    """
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
        classify=args.classify,
        num_cls_classes=args.num_cls_classes,
        cls_model="obj_ptr"
    )
    if ckpt is not None:
        model.load_state_dict(ckpt, strict=True)
    model.eval()

    rng = np.random.default_rng(args.seed)
    batch_size = 1
    stack_mod = not args.dual_encoders

    print("Loading dataset...")
    loader = load_dataset(
        data_key=args.data_key,
        data_dir=args.data_dir,
        split=split,
        fold=args.fold,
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

    vis_loader = load_dataset(
        data_key=args.data_key,
        data_dir=args.data_dir,
        split=split,
        fold=args.fold,
        img_size=model.image_size,
        batch_size=batch_size,
        num_workers=args.num_workers,
        stack_mod=not args.dual_encoders,
        visualise=True,
        resize_method=args.resize_method,
        z_norm=args.z_norm,
        split_suffix=args.split_suffix,
        apply_aug=False,
        shuffle=False,
    )

    with torch.inference_mode():        
        for i, (batch, vis_batch) in enumerate(zip(loader, vis_loader)):
            if i == sample_n:
                break
        imgs = batch["data"].to(device)
        segs = batch["label"]
        seg = segs[0]

        ### Generate prompts ###
        slice_idxs = []
        points = labels = bboxs = None
        prompt_mask = seg.numpy()
        num_prompts = args.num_prompts
        # Decide whether to split unifromly or randomly
        if args.prompt_slice_selection == "uniform":
            slice_idxs = get_eq_split_obj_slices(prompt_mask, num_slices=num_prompts)
        elif args.prompt_slice_selection == "random":
            slice_idxs = get_random_split_obj_slices(prompt_mask, num_slices=num_prompts, rng=rng)
        else:
            raise ValueError(f"Unknown prompt slice selection method: {args.prompt_slice_selection}")
        bboxs = []
        for slice_idx in slice_idxs:
            bbox = generate_bbox(prompt_mask[slice_idx], noise=args.bbox_noise, rng=rng)
            bboxs.append(bbox)

        with torch.cuda.amp.autocast(enabled=args.amp_enabled, dtype=torch.bfloat16):
            img = imgs[0]
            pred, ptr_attns = model.get_final_attn(
                img=img,
                prompt_idxs=slice_idxs,
                points=points if points is not None else [None] * len(slice_idxs),
                labels=labels if labels is not None else [None] * len(slice_idxs),
                boxs=bboxs if bboxs is not None else [None] * len(slice_idxs),
            )

            ptr_attns = ptr_attns.reshape(ptr_attns.shape[0], -1)
            if use_gt:
                print("Using ground truth masks...")
                obj_msk = seg
            else:
                print("Using predicted masks...")
                obj_msk = pred.reshape(pred.shape[0], *pred.shape[-2:])
            obj_present = (obj_msk > 0).any(dim=(1,2))
            obj_slc = obj_present.nonzero().squeeze([1])

            vis_img = vis_batch["data"][0].to(device)
            if stack_mod:
                vis_img = vis_img[obj_slc]
            else:
                vis_img = vis_img[mod_idx, obj_slc]

            ptr_attns = ptr_attns[obj_slc]
            mask = seg[obj_slc]
            D, HW = ptr_attns.shape
            if show_middle_slc:
                slc_ns = [D//2]
            else:
                slc_ns = range(D)
            for slc_n in slc_ns:
                img_s = vis_img[slc_n]
                attn_slc = ptr_attns[slc_n]
                mask_s = mask[slc_n]
                H = W = int(np.sqrt(HW))
                attn_slc = attn_slc.reshape(H, W)  
                cls_label = int(batch["cls_label"][0].numpy())
                show_attn_overlay(img=img_s, attn_map=attn_slc, mask=mask_s, sample_n=sample_n, slc_n=slc_n, cls_label=cls_label)



def main():
    args, device = setup_env()
    ckpt = load_model_weights(args.model_ckpt_path, device) if args.load_model_ckpt else None
    display_ptr_attention_map(args, ckpt, device=device)


if __name__ == "__main__":
    main()
