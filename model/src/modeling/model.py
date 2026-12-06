import torch
import torch.nn as nn
import torch.nn.functional as F
from .sam2_petct_build import build_sam2_petct


def load_model_weights(path, device="cpu"):
    """Load a raw state dict or weights stored under the checkpoint's model key."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return checkpoint["model"] if "model" in checkpoint else checkpoint


class ClsEmbedding(nn.Module):
    """
    Use SAM2 embeddings for classification
    """
    def __init__(
            self,
            p_drop=0.2,
            enc_dim=256,
            num_classes=3, # Depending on dataset task
        ):
        super(ClsEmbedding, self).__init__()
        self.p_drop = p_drop

        self.conv_classifier = nn.Sequential(
            nn.Conv3d(enc_dim, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.Dropout3d(self.p_drop),

            nn.Conv3d(128, 64, kernel_size=3, padding=1), 
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Dropout3d(self.p_drop),

            nn.AdaptiveAvgPool3d((1,1,1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(self.p_drop),
            nn.Linear(32, num_classes)
        )
    
    @property
    def device(self):
        return next(self.parameters()).device

    def pad_depth_to_3(self, x):
        # x: [C, D, H, W]
        d = x.shape[1]
        if d >= 3:
            return x
        pad = 3 - d
        return F.pad(x, (0, 0, 0, 0, 0, pad))
    
    def forward(self, obj_feats):
        obj_feats = self.pad_depth_to_3(obj_feats)
        logits = self.conv_classifier(obj_feats.unsqueeze(0))
        y = logits
        return y
    

class ClsProbe(nn.Module):
    """
    Use object pointers (from SAM2) for classification
    """
    def __init__(
            self, 
            enc_dim=256, 
            p_drop=0.2,
            num_classes=3, # Depending on dataset task    
        ):
        super().__init__()
        self.rep_norm = nn.LayerNorm(enc_dim)
        self.dropout = nn.Dropout(p_drop)

        self.classifier = nn.Linear(enc_dim, num_classes)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, x):
        rep = x.mean(dim=1)
        rep = self.rep_norm(rep)
        rep = self.dropout(rep)
        logits = self.classifier(rep)
        return logits

class Adapter(nn.Module):
    """
    Receive blocks from the hiera image encoder of SAM2
    Residual block with down-projection and up-sample
    """
    def __init__(self, blk, adapter_dim=32):
        super(Adapter, self).__init__()
        self.block = blk # Hiera block
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, dim),
            nn.GELU()
        )

    def forward(self, x):
        prompt = self.prompt_learn(x)
        prompted = x + prompt
        net = self.block(prompted)
        return net

class Model(nn.Module):
    """
    Supports 3D PET/CT volumes and single-frame RGB images
    use_adapters: Whether to incorporate adaptes in image encoders
    adapter_freq: Every how many blocks to incorporate adapters (starting from the middle for compouational efficiency)
    adapter_dim: Dimensionality of adapter projection 
    bidir_prop: Whether to do bidirectional propagation or single direction
    reset_bi: Reset memory when doing bidirectional prop (after first pass)
    ft_modules: What SAM2 modules to fully fine-tune
    multi_gpus: If True expect up to 3 Gpus else 1
    forward_backbone_per_slice: If True precompute slice embeddings before tracking
    dual_encoders: Have two separate encoders for PET and CT
    """
    def __init__(
            self, 
            sam_cfg,
            sam_checkpoint=None, 
            device="cuda", 
            mode="eval", 
            use_adapters=False,
            adapter_freq=None,
            adapter_dim=32,
            bidir_prop=False, 
            reset_bi=False, 
            ft_modules=["sam_mask_decoder", "sam_prompt_encoder"],
            multi_gpus=True,
            forward_backbone_per_slice=True,
            dual_encoders=False,
            segment=True,
            classify=False,
            num_cls_classes=None,
            cls_model="obj_ptr"
        ):
        super(Model, self).__init__()
        self.use_adapters = use_adapters
        self.adapter_freq = adapter_freq
        self.adapter_dim = adapter_dim
        self.bidir_prop = bidir_prop
        self.reset_bi = reset_bi
        self.ft_modules = ft_modules
        self.mode = mode
        self.device=device # Default (i.e. just cuda:0 in multi setup)
        self.multi_gpus=multi_gpus and torch.cuda.device_count() > 1 # coda:0, cuda:1, cuda:2 if True
        self.forward_backbone_per_slice = forward_backbone_per_slice if segment else False
        self.dual_encoders = dual_encoders
        self.segment = segment
        self.classify = classify
        self.num_cls_classes = num_cls_classes
        self.cls_model = cls_model
        
        ############ Summary #################
        print("==============================")
        print("Model Initialization Summary:")
        print("==============================")
        print(f"FT modules: {self.ft_modules}")
        print(f"Adapters enabled: {self.use_adapters}{'-'+str(self.adapter_freq)+'/'+str(self.adapter_dim) if self.use_adapters else ''}")
        print(f"Fuse after encoding: {self.dual_encoders}")
        print(f"Segment: {self.segment}")
        print(f"Classify: {self.classify}")
        if self.classify:
            print(f"Classification Model: {self.cls_model} (C:{self.num_cls_classes})")
        print("==============================")
        ######################################

        self.sam2_petct = build_sam2_petct(
            sam_cfg, 
            sam_checkpoint, 
            device=self.device,
            mode=self.mode, 
            forward_backbone_per_slice=self.forward_backbone_per_slice,
            dual_encoders=self.dual_encoders,
        )
        self.setup_sam2_petct()
        if self.dual_encoders:
            self.setup_fusion()

        if self.classify:
            if self.cls_model == "obj_ptr":
                enc_dim = 256
                self.classifier = ClsProbe(enc_dim=enc_dim, num_classes=self.num_cls_classes).to("cuda:0")
            elif self.cls_model == "embedding":
                if self.dual_encoders:
                    enc_dim = 512
                else:
                    enc_dim = 256
                self.classifier = ClsEmbedding(enc_dim=enc_dim, num_classes=self.num_cls_classes).to("cuda:0")
            else:
                raise ValueError(f"Unknown Cls model: {self.cls_model}")

    @property
    def image_size(self):
        return self.sam2_petct.image_size
    
    @property
    def sam_loss(self):
        return self.sam2_petct.loss

    def setup_sam2_petct(self): 
        # Enable gradients for fine-tuned mudles
        for name, param in self.sam2_petct.named_parameters():
            param.requires_grad = self.mode == "train" and any(module in name for module in self.ft_modules)

        # Add adapters to sam2 encoder
        if self.use_adapters:
            blocks = []
            num_adapters = 0
            for i, block in enumerate(self.sam2_petct.image_encoder.trunk.blocks):
                # Enforce adapters to later blocks
                num_blocks = len(self.sam2_petct.image_encoder.trunk.blocks)
                if (i+1) >= num_blocks // 2 and (i+1) % self.adapter_freq == 0:
                    adapter = Adapter(block, adapter_dim=self.adapter_dim)
                    if self.mode != "train":
                        for param in adapter.parameters():
                            param.requires_grad = False
                    blocks.append(adapter)
                    num_adapters += 1
                else:
                    blocks.append(block)
            print("Number of adapters:", num_adapters)
            self.sam2_petct.image_encoder.trunk.blocks = nn.Sequential(*blocks)

        if self.multi_gpus:
            self.sam2_petct.image_encoder.to("cuda:1")
        else:
            self.sam2_petct.image_encoder.to(self.device)

    def setup_fusion(self):
        self.sam2_petct.setup_modality_encoders(device="cuda:0")
        if self.multi_gpus and torch.cuda.device_count() > 2:
            self.sam2_petct.image_encoder_ct.to("cuda:2")
        for param in self.sam2_petct.modality_fusion.parameters():
            param.requires_grad = self.mode == "train"

    def get_sam_module(self, module_name):
        return getattr(self.sam2_petct, module_name)
        
    def forward(self, img, prompt_idxs=[], points=None, labels=None, boxs=None, skip_cls=False, gt_msk=None, logs=False):
        if self.multi_gpus:
            if self.dual_encoders:
                img_pet = img[0]
                img_ct = img[1]
                if torch.cuda.device_count() > 2:
                    img = [img_pet.to("cuda:1"), img_ct.to("cuda:2")]
                else:
                    img = [img_pet.to("cuda:1"), img_ct.to("cuda:1")]
            else:
                img = img.to("cuda:1")
        # Setup state
        backbone_out = self.sam2_petct.setup_state(img=img, prompt_idxs=prompt_idxs, points=points, labels=labels, boxs=boxs, device=self.device)
        if self.segment:
            # Segment
            if self.bidir_prop:
                if len(prompt_idxs) > 0:
                    start_idx = prompt_idxs[(len(prompt_idxs) - 1) // 2] # Middle annotation
                else:
                    start_idx = len(img) // 2 # If no prompts start from the middle of the img
                # Backwards
                if logs:
                    print(f"Backwards propagation...")
                outputs_b, output_dict_b, preds_b, obj_ptrs_b = self.sam2_petct(backbone_out=backbone_out, start_idx=start_idx, reverse=True)
                
                # Results from previous propagation are not used
                if self.reset_bi:
                    self._reset_propagation(output_dict_b)
                
                # Forward
                if logs:
                    print(f"Forward propagation...")
                outputs_f, _, preds_f, obj_ptrs_f = self.sam2_petct(backbone_out=backbone_out, start_idx=start_idx + 1, reverse=False, prev_output_dict=output_dict_b)
                
                outputs = outputs_b + outputs_f
                preds = torch.cat((preds_b, preds_f), dim=0)
                obj_ptrs = torch.cat((obj_ptrs_b, obj_ptrs_f), dim=0)
            else:
                outputs, _, preds, obj_ptrs = self.sam2_petct(backbone_out=backbone_out, start_idx=0, reverse=False)
        else:
            outputs = preds = obj_ptrs = None

        # Classify
        if self.classify and not skip_cls:
            if self.cls_model == "obj_ptr":
                obj_ptrs_c = obj_ptrs.permute(1, 0, 2)
                # Use tumour slices
                obj_msk = preds.reshape(preds.shape[0], *preds.shape[-2:])
                obj_present = (obj_msk > 0).any(dim=(1,2))
                if not obj_present.any():
                    # Use GT maks for slice selection if no tumour is predicted (There is always a tumour!)
                    obj_present = (gt_msk > 0).any(dim=(1,2))
                if obj_present.any():
                    obj_slc = obj_present.nonzero().squeeze([1])
                    obj_ptrs_c = obj_ptrs_c[:, obj_slc, :]
                    cls_logits = self.classifier(obj_ptrs_c)
                else:
                    cls_logits = None
            elif self.cls_model == "embedding":
                if self. dual_encoders:
                    pet_feats = backbone_out["pet_vision_features"].permute(1, 0, 2, 3)
                    ct_feats = backbone_out["ct_vision_features"].permute(1, 0, 2, 3)
                    fused_feats = torch.cat([pet_feats, ct_feats], dim=0)
                else:
                    fused_feats = backbone_out["vision_features"].permute(1, 0, 2, 3)
                if self.segment:
                    obj_msk = preds.reshape(preds.shape[0], *preds.shape[-2:]) # Soft mask
                else:
                    obj_msk = gt_msk # Hard Mask
                obj_present = (obj_msk > 0).any(dim=(1,2))
                if not obj_present.any():
                    # Use GT maks for slice selection if no tumour is predicted (There is always a tumour!)
                    obj_present = (gt_msk > 0).any(dim=(1,2))
                if obj_present.any():
                    obj_slc = obj_present.nonzero().squeeze([1])
                    obj_feats = fused_feats[:, obj_slc, :, :]
                    cls_logits = self.classifier(obj_feats)
                else:
                    cls_logits = None
        else:
            cls_logits = None

        return outputs, preds, backbone_out, cls_logits, obj_ptrs

    def get_final_attn(self, img, prompt_idxs=[], points=None, labels=None, boxs=None, logs=False):
        if self.multi_gpus:
            if self.dual_encoders:
                img_pet = img[0]
                img_ct = img[1]
                if torch.cuda.device_count() > 2:
                    img = [img_pet.to("cuda:1"), img_ct.to("cuda:2")]
                else:
                    img = [img_pet.to("cuda:1"), img_ct.to("cuda:1")]
            else:
                img = img.to("cuda:1")
        backbone_out = self.sam2_petct.setup_state(img=img, prompt_idxs=prompt_idxs, points=points, labels=labels, boxs=boxs, device=self.device)
        if self.bidir_prop:
            if len(prompt_idxs) > 0:
                start_idx = prompt_idxs[(len(prompt_idxs) - 1) // 2] # Middle annotation
            else:
                start_idx = len(img) // 2 # If no prompts start from the middle of the img
            # Backwards
            if logs:
                print(f"Backwards propagation...")
            output_dict_b, preds_b, ptr_attns_b = self.sam2_petct(backbone_out=backbone_out, start_idx=start_idx, reverse=True, return_final_attn=True)
            
            # Results from previous propagation are not used
            if self.reset_bi:
                self._reset_propagation(output_dict_b)
            
            # Forward
            if logs:
                print(f"Forward propagation...")
            _, preds_f, ptr_attns_f = self.sam2_petct(backbone_out=backbone_out, start_idx=start_idx + 1, reverse=False, prev_output_dict=output_dict_b, return_final_attn=True)
            
            preds = torch.cat((preds_b, preds_f), dim=0)
            ptr_attns = torch.cat((ptr_attns_b, ptr_attns_f), dim=0)
        else:
            _, preds, ptr_attns = self.sam2_petct(backbone_out=backbone_out, start_idx=0, reverse=False, return_final_attn=True)

        return preds, ptr_attns

    def _reset_propagation(self, output_dict, remove_cond=False):
        """
        Remove all non-conditional (and optionally conditional) predictions made.
        """
        output_dict["non_cond_frame_outputs"].clear()
        if remove_cond:
            output_dict["cond_frame_outputs"].clear()
