import torch
import sys
import copy
from tqdm import tqdm
import torch.nn as nn
from .sam2.modeling.sam2_base import SAM2Base
from .sam2.training.loss_fns import MultiStepMultiMasksAndIous
"""
Modified SAM2 for 3D PET/CT images and training
"""

# Used for PET/CT encoder feature fusion
class ModalityFusion(nn.Module):
    def __init__(self):
        super().__init__()

        alpha = nn.Parameter(torch.tensor(0.5))
        self.alphas = nn.ParameterList([alpha] * 3)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, pet_output, ct_output):
        # Fusing vision features, positional encodings, and FPN levels using the same weight
        fused_features = self.alphas[0] * pet_output["vision_features"].to(self.device) + (1 - self.alphas[0]) * ct_output["vision_features"].to(self.device)
        fused_pos_enc = [
            self.alphas[1] * pet.to(self.device) + (1 - self.alphas[1]) * ct.to(self.device)
            for pet, ct in zip(pet_output["vision_pos_enc"], ct_output["vision_pos_enc"])
        ]
        fused_backbone_fpn = [
            self.alphas[2] * pet.to(self.device) + (1 - self.alphas[2]) * ct.to(self.device)
            for pet, ct in zip(pet_output["backbone_fpn"], ct_output["backbone_fpn"])
        ]

        return {
            "pet_vision_features": pet_output["vision_features"], 
            "ct_vision_features": ct_output["vision_features"],
            "pet_vision_pos_enc": pet_output["vision_pos_enc"],
            "ct_vision_pos_enc": ct_output["vision_pos_enc"],
            "pet_backbone_fpn": pet_output["backbone_fpn"], 
            "ct_backbone_fpn": ct_output["backbone_fpn"],
            "vision_features": fused_features,
            "vision_pos_enc": fused_pos_enc,
            "backbone_fpn": fused_backbone_fpn
        }

class SAM2_PETCT(SAM2Base):
    def __init__(
        self,
        forward_backbone_per_slice=True,
        dual_encoders=False,
        **kwargs,
        ):
        super().__init__(**kwargs)
        self.forward_backbone_per_slice = forward_backbone_per_slice
        self.dual_encoders = dual_encoders
        self.loss = None # Original loss used in SAM2 (Used in training mode)

    def set_loss(self, loss: MultiStepMultiMasksAndIous):
        self.loss = loss
    
    def setup_modality_encoders(self, device=None):
        """
        Create separate modality encoders for PET and CT, and a fusion module
        """
        if device is None:
            device = self.device
        self.image_encoder_pet = self.image_encoder
        self.image_encoder_ct = copy.deepcopy(self.image_encoder)
        self.modality_fusion = ModalityFusion().to(device)

    def setup_state(
        self, 
        img,  
        prompt_idxs,
        points=None,
        labels=None,
        boxs=None,
        device=torch.device("cuda"),
        ):
        """
        Set model params and prepare prompts
        prompt_idxs: Slices in the scan which we prompt
        points, labels: Point prompting
        boxs: Box prompting
        """
        if self.dual_encoders:
            # PET an CT sparately (0: PET, 1: CT)
            img_pet = img[0]
            img_ct = img[1]
            num_slices = len(img_pet)
            if not self.forward_backbone_per_slice:
                # precompute image features on all slices before tracking
                # print("Precomputing image features for all slices...")
                backbone_out_pet = self.forward_image(img_pet, image_encoder=self.image_encoder_pet)
                backbone_out_ct = self.forward_image(img_ct, image_encoder=self.image_encoder_ct)
                backbone_out = self.modality_fusion(backbone_out_pet, backbone_out_ct)
            else:
                # defer image feature computation on a slice until it's being tracked
                print("Defer image feature computation per slice...")
                backbone_out = {"backbone_fpn": None, "vision_pos_enc": None}
            backbone_out["images_pet"] = img_pet
            backbone_out["images_ct"] = img_ct
        else:
            # PET and CT already combined in single RGB representation ([PET,CT,CT])
            num_slices = len(img)
            if not self.forward_backbone_per_slice:
                # precompute image features on all slices before tracking
                # print("Precomputing image features for all slices...")
                backbone_out = self.forward_image(img)
            else:
                # defer image feature computation on a slice until it's being tracked
                print("Defer image feature computation per slice...")
                backbone_out = {"backbone_fpn": None, "vision_pos_enc": None}
            backbone_out["images"] = img

        backbone_out["device"] = device # Default
        backbone_out["num_slices"] = num_slices

        backbone_out["init_cond_slices"] = prompt_idxs
        backbone_out["slices_not_in_init_cond"] = [
            t for t in range(0, num_slices) if t not in prompt_idxs
        ]
        assert len(boxs) == len(prompt_idxs), "Number of prompt idxs should be the same as number of bboxs"
        assert len(points) == len(prompt_idxs), "Number of prompt idxs should be the same as number of points"
        assert len(labels) == len(prompt_idxs), "Number of prompt idxs should be the same as number of labels"
        backbone_out.setdefault("point_inputs_per_slice", {})
        backbone_out.setdefault("mask_inputs_per_slice", {})
        for i in range(len(prompt_idxs)):
            backbone_out = self._prepare_prompts(backbone_out, prompt_idx=prompt_idxs[i], points=points[i], labels=labels[i], box=boxs[i])
        return backbone_out

    def forward(self,
        backbone_out, 
        start_idx=None,
        reverse=False,
        prev_output_dict=None,
        return_final_attn=False,
        ):
        """
        Final attn return attention map for object pointer used for visualisation purposes
        """
        outputs, output_dict, all_obj_ptrs, all_ptr_attns = self.petct_tracking(
            backbone_out=backbone_out,
            start_slice_idx=start_idx,
            reverse=reverse,
            output_dict=prev_output_dict,
            return_final_attn=return_final_attn,
        )

        preds = torch.stack([d["multistep_pred_masks_high_res"] for d in outputs]) # ordered
        all_obj_ptrs = torch.stack(all_obj_ptrs)

        if return_final_attn:
            all_ptr_attns = torch.stack(all_ptr_attns)
            return output_dict, preds, all_ptr_attns

        return outputs, output_dict, preds, all_obj_ptrs
        
    
    def petct_tracking(
        self,
        backbone_out,
        start_slice_idx = None,
        reverse=False,
        output_dict=None,
        return_final_attn=False,
    ):
        """
        Run entire 3D PET/CT scan prediction.
        Run one axial slice at a time
        Start frame idx is the one we conditioned on (with prompts).
        """
        img_feats_already_computed = backbone_out["backbone_fpn"] is not None
        if img_feats_already_computed:
            # Prepare the backbone features
            (
                _,
                vision_feats,
                vision_pos_embeds,
                feat_sizes,
            ) = self._prepare_backbone_features(backbone_out)

        num_slices = backbone_out["num_slices"]
        init_cond_slices = backbone_out["init_cond_slices"]

        assert len(init_cond_slices) > 0, "At least one prompt required!"
        # set start index, end index, and processing order
        if start_slice_idx is None:
            middle_idx = (len(init_cond_slices) - 1) // 2
            start_slice_idx = init_cond_slices[middle_idx]
            
        if reverse:
            end_slice_idx = 0
            processing_order = range(start_slice_idx, end_slice_idx - 1, -1)
        else:
            end_slice_idx = num_slices - 1
            processing_order = range(start_slice_idx, end_slice_idx + 1, 1)

        # Put conditiong slices to the front if they exist in the original range
        cond_slices = [i for i in processing_order if i in init_cond_slices]
        non_cond_slices = [i for i in processing_order if i not in init_cond_slices]
        processing_order = cond_slices + non_cond_slices

        # Can use memory from previous predictions
        if output_dict is None: 
            output_dict = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
        for slice_idx in tqdm(processing_order, desc="propagate in 3D image", file=sys.stdout):
            img_id = torch.tensor([slice_idx])
            if img_feats_already_computed:
                current_vision_feats = [x[:, img_id] for x in vision_feats]
                current_vision_pos_embeds = [x[:, img_id] for x in vision_pos_embeds]
            else:
                (
                    _,
                    current_vision_feats,
                    current_vision_pos_embeds,
                    feat_sizes,
                ) = self._prepare_backbone_features_per_slice(backbone_out=backbone_out, img_id=img_id)

            self._track_slice(
                backbone_out=backbone_out,
                slice_idx=slice_idx,
                current_vision_feats=[feats.to(self.device) for feats in current_vision_feats],
                current_vision_pos_embeds=[feats.to(self.device) for feats in current_vision_pos_embeds],
                feat_sizes=feat_sizes,
                output_dict=output_dict,
                reverse=reverse,
                return_final_attn=return_final_attn,
            )

        # turn `output_dict` into a list for loss function
        all_slice_outputs = {}
        all_slice_outputs.update(output_dict["cond_frame_outputs"])
        all_slice_outputs.update(output_dict["non_cond_frame_outputs"])
        if reverse:
            start_range = end_slice_idx
            end_range = start_slice_idx + 1
        else:
            start_range = start_slice_idx
            end_range = end_slice_idx + 1
        all_slice_outputs = [all_slice_outputs[t] for t in range(start_range, end_range)]
        # Make DDP happy with activation checkpointing by removing unused keys
        all_obj_ptrs = [d["obj_ptr"] for d in all_slice_outputs]
        if return_final_attn:
            all_ptr_attns = [d["ptr_attn"] for d in all_slice_outputs]
        else:
            all_ptr_attns = None
        all_slice_outputs = [
            {k: v for k, v in d.items() if (k != "obj_ptr" and k != "ptr_attn")} for d in all_slice_outputs
        ]
        return all_slice_outputs, output_dict, all_obj_ptrs, all_ptr_attns

    def forward_image(self, img_batch: torch.Tensor, image_encoder=None):
        """Get the image feature on the input batch."""
        if image_encoder is None:
            image_encoder = self.image_encoder # Default encoder (single)
        backbone_out = image_encoder(img_batch)
        if self.use_high_res_features_in_sam:
            # precompute projected level 0 and level 1 features in SAM decoder
            # to avoid running it again on every SAM click
            backbone_out["backbone_fpn"][0] = self.sam_mask_decoder.conv_s0(
                backbone_out["backbone_fpn"][0].to(self.device)
            )
            backbone_out["backbone_fpn"][1] = self.sam_mask_decoder.conv_s1(
                backbone_out["backbone_fpn"][1].to(self.device)
            )
        return backbone_out
    
    def track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dict,
        num_frames,
        track_in_reverse=False,
        run_mem_encoder=True,
        prev_sam_mask_logits=None,
        return_final_attn=False,
    ):
        current_out, sam_outputs, _, _ = self._track_step(
            frame_idx,
            is_init_cond_frame,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
            point_inputs,
            mask_inputs,
            output_dict,
            num_frames,
            track_in_reverse,
            prev_sam_mask_logits,
            return_final_attn=return_final_attn,
        )

        if return_final_attn:
            (
                low_res_multimasks,
                high_res_multimasks,
                ious,
                low_res_masks,
                high_res_masks,
                obj_ptr,
                object_score_logits,
                ptr_attn,
            ) = sam_outputs
        else:
            (
                low_res_multimasks,
                high_res_multimasks,
                ious,
                low_res_masks,
                high_res_masks,
                obj_ptr,
                object_score_logits,
            ) = sam_outputs

        current_out["multistep_pred_masks"] = low_res_masks
        current_out["multistep_pred_masks_high_res"] = high_res_masks
        current_out["multistep_pred_multimasks"] = [low_res_multimasks]
        current_out["multistep_pred_multimasks_high_res"] = [high_res_multimasks]
        current_out["multistep_pred_ious"] = [ious]
        current_out["multistep_point_inputs"] = [point_inputs]
        current_out["multistep_object_score_logits"] = [object_score_logits]

        # Use the final prediction (after all correction steps for output and eval)
        current_out["pred_masks"] = low_res_masks
        current_out["pred_masks_high_res"] = high_res_masks
        current_out["obj_ptr"] = obj_ptr
        if return_final_attn:
            current_out["ptr_attn"] = ptr_attn

        # Finally run the memory encoder on the predicted mask to encode
        # it into a new memory feature (that can be used in future frames)
        self._encode_memory_in_output(
            current_vision_feats,
            feat_sizes,
            point_inputs,
            run_mem_encoder,
            high_res_masks,
            object_score_logits,
            current_out,
        )
        return current_out
    
    def _prepare_prompts(
        self,
        backbone_out,
        prompt_idx,
        points=None,
        labels=None,
        box=None,
    ):
        """
        Not supporting interactive prompts
        Box prompts are ultimately converted to point and label prompts
        """
        if (points is not None) != (labels is not None):
            raise ValueError("Points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("At least one of points or box must be provided as input")

        device = backbone_out["device"]
        if points is not None:
            if not isinstance(points, torch.Tensor):
                points = torch.tensor(points, dtype=torch.float32, device=device)
            if not isinstance(labels, torch.Tensor):
                labels = torch.tensor(labels, dtype=torch.int32, device=device)
            
            if points.dim() == 2:
                points = points.unsqueeze(0)  # add batch dimension
            if labels.dim() == 1:
                labels = labels.unsqueeze(0)  # add batch dimension
        # If `box` is provided, we add it as the first two points with labels 2 and 3
        elif box is not None:
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=device)
            box_labels = box_labels.reshape(1, 2)
            points = box_coords
            labels = box_labels

        points = points.to(device)
        labels = labels.to(device)

        point_inputs =  {"point_coords": points, "point_labels": labels}
        backbone_out["point_inputs_per_slice"][prompt_idx] = point_inputs
        return backbone_out
    
    def _track_slice(
        self,
        backbone_out,
        slice_idx,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        output_dict,
        reverse=False,
        run_mem_encoder=True,
        return_final_attn=False,
    ):
        is_init_cond_slice = slice_idx in backbone_out["init_cond_slices"]
        current_out = self.track_step(
            frame_idx=slice_idx,
            is_init_cond_frame= is_init_cond_slice,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=backbone_out["point_inputs_per_slice"].get(slice_idx, None),
            mask_inputs=backbone_out["mask_inputs_per_slice"].get(slice_idx, None),
            output_dict=output_dict,
            num_frames=backbone_out["num_slices"],
            track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            return_final_attn=return_final_attn,
        )

        if is_init_cond_slice:
            output_dict["cond_frame_outputs"][slice_idx] = current_out
        else:
            output_dict["non_cond_frame_outputs"][slice_idx] = current_out

        return current_out
    
    def _prepare_backbone_features_per_slice(self, backbone_out, img_id):
        """Calculate encoding embeddings for one axial slice."""
        if self.dual_encoders:
            img_slice_pet = backbone_out["images_pet"][img_id]
            img_slice_ct = backbone_out["images_ct"][img_id]
            slice_backbone_out_pet = self.forward_image(
                img_slice_pet, image_encoder=self.image_encoder_pet
            )
            slice_backbone_out_ct = self.forward_image(
                img_slice_ct, image_encoder=self.image_encoder_ct
            )
            slice_backbone_out = self.modality_fusion(
                slice_backbone_out_pet, slice_backbone_out_ct
            )
        else:
            img_slice = backbone_out["images"][img_id]
            slice_backbone_out = self.forward_image(img_slice)

        _, vision_feats, vision_pos_embeds, feat_sizes = self._prepare_backbone_features(
            slice_backbone_out
        )
        return slice_backbone_out, vision_feats, vision_pos_embeds, feat_sizes