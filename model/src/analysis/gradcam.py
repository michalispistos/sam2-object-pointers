import torch
import math
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ..modeling.model import Model, load_model_weights
from ..setup import setup_env
from ..dataset.datasets import load_dataset
from ..utils.plotting import show_mask

"""
GradCAM implemntations
!!! Meant to be used with SAM2 embedding-based classifier!!!
"""
 
class GradCAM3D:
    """
    Model input shape: [B, C, D, H, W]
    Returns CAM shape: [B, D, H, W]
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self.bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()

    def __call__(self, img, gt_msk, prompt_idxs=[], points=[], labels=[], boxs=[]):
        self.model.zero_grad(set_to_none=True)

        _, _, _, logits, _ = self.model(
            img=img,
            gt_msk=gt_msk,
            prompt_idxs=prompt_idxs,
            points=points,
            labels=labels,
            boxs=boxs,
        )
        score = logits.sum()
        score.backward()
        acts = self.activations
        grads = self.gradients

        weights = grads.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * acts).sum(dim=1)        
        cam = F.relu(cam)

        cam_min = cam.flatten(1).min(dim=1)[0].view(-1, 1, 1, 1)
        cam_max = cam.flatten(1).max(dim=1)[0].view(-1, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam, logits


def upsample_cam(cam, target_size):
    """
    Upsample gradcam to original image resolution
    """
    cam_up = F.interpolate(
        cam.unsqueeze(1),
        size=target_size,
        mode="trilinear",
        align_corners=False
    ).squeeze(1)
    return cam_up

def show_cam_grid(
    img,
    cam,
    max_cols=6,
    alpha=0.4,
    cmap_img="gray",
    cmap_cam="jet",
    show_middle_slc=False,
    mask=None,
):

    img = img.detach().cpu()
    cam = cam.detach().cpu()
    n_slices = img.shape[0]

    if show_middle_slc:
        cols = rows = 1
    else:
        cols = min(max_cols, n_slices)
        rows = math.ceil(n_slices / cols)
    _, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    axes = [ax for row in axes for ax in row]
    for ax in axes[n_slices:]:
        ax.axis("off")

    if show_middle_slc:
        slc_ns = [n_slices//2]
    else:
        slc_ns = range(n_slices)
    for i in slc_ns:
        if show_middle_slc:
            ax = axes[0]
        else:
            ax = axes[i]

        img_s = img[i]
        heat = cam[i]

        ax.imshow(img_s, cmap=cmap_img)
        ax.imshow(heat, cmap=cmap_cam, alpha=alpha)
        if mask is not None:
            show_mask(mask[i], ax, show_contour=True)

        ax.set_title(f"Slice {int(i)}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def run_gradcam(args, sample_ns=[], ckpt=None, split="test", show_middle_slc=False, device="cuda"):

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
        segment=False,
        classify=True,
        num_cls_classes=args.num_cls_classes,
        cls_model="embedding"
    )
    if ckpt is not None:
        model.load_state_dict(ckpt, strict=True)
    model.eval()

    batch_size = 1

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

    processed_samples=0
    for i, (batch, vis_batch) in enumerate(zip(loader, vis_loader)):
        if i in sample_ns:
            print(f"################## Sample {i} ######################")
            img = batch["data"][0].to(device)
            seg = batch["label"][0].to(device)
            cls_label = batch["cls_label"][0]

            target_layer = model.classifier.conv_classifier[4] # Last Conv layer
            cam_extractor = GradCAM3D(model, target_layer)

            H, W = img.shape[-2:]
            try:
                with torch.enable_grad():
                    cam, logits = cam_extractor(img, seg)
            except Exception as e:
                print(f"CAM extraction failed: {e}")
                continue
            finally:
                cam_extractor.remove_hooks()
            target_size = (cam.shape[1], H, W)
            cam_up = upsample_cam(cam, target_size=target_size)

            obj_present = (seg > 0).any(dim=(1,2))
            obj_slc = obj_present.nonzero().squeeze([1])
            img_vis = vis_batch["data"][0].to(device) 
            if args.dual_encoders:
                img_vis = img_vis[1, obj_slc, 0]
            else:
                img_vis = img_vis[obj_slc].permute(0, 2, 3, 1) / 255.0
            cam_up = cam_up[:, :len(obj_slc)]

            print("GT label:", cls_label)

            show_cam_grid(
                img=img_vis,
                cam=cam_up[0],
                show_middle_slc=show_middle_slc,
                mask=seg[obj_slc]
            )
            processed_samples +=1
        if processed_samples == len(sample_ns):
            break

def main():
    args, device = setup_env()
    ckpt = load_model_weights(args.model_ckpt_path, device) if args.load_model_ckpt else None
    run_gradcam(args, sample_ns=[0], ckpt=ckpt, device=device)

if __name__ == "__main__":
    main()
