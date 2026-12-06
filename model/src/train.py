import os
import torch
import numpy as np
import torch.nn as nn
import torch.optim as opt
from .modeling.model import Model, load_model_weights
from .utils.prompting import generate_bbox, get_eq_split_obj_slices, get_random_split_obj_slices
from .dataset.datasets import load_dataset
from .setup import setup_env
from .utils.randomness import capture_rng_state, restore_rng_state
from .utils.prompting import create_bboxs
from .modeling.sam2.training.loss_fns import CORE_LOSS_KEY
from torch.optim.lr_scheduler import _LRScheduler

class PolyLRScheduler(_LRScheduler):
    def __init__(self, optimizer, initial_lr: float, max_steps: int, exponent: float = 0.9, current_step: int = None):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.max_steps = max_steps
        self.exponent = exponent
        self.ctr = 0
        super().__init__(optimizer, current_step if current_step is not None else -1, False)

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1

        new_lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr

class Trainer(object):
    def __init__(self, args, model: Model, device="cuda"):
        self.args = args
        self.model = model
        self.device = torch.device(device)
        self.current_epoch = 0
        self.setup()

    def setup(self):
        self.ft_modules = self.get_ft_modules()
        self.create_optimizers_and_schedulers()
        # Scaler #
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.args.amp_enabled,
            init_scale=self.args.scaler_init_scale,
        )

        if self.args.load_model_ckpt and not self.args.resume_last_train_ckpt:
            self.load_model_state()

    # SAM2 fine tune modules
    def get_ft_modules(self):
        ft_modules = []
        if self.args.segment:
            for module_name in self.args.ft_modules:
                module = self.model.get_sam_module(module_name)
                ft_modules.append(module)
            
        if self.model.use_adapters:
            if self.model.dual_encoders:
                img_encoder_pet = self.model.get_sam_module("image_encoder_pet")
                img_encoder_ct = self.model.get_sam_module("image_encoder_ct")
                ft_modules.append(img_encoder_pet)
                ft_modules.append(img_encoder_ct)
                if self.args.segment:
                    modality_fusion = self.model.get_sam_module("modality_fusion")
                    ft_modules.append(modality_fusion)
            else:
                img_encoder = self.model.get_sam_module("image_encoder")
                ft_modules.append(img_encoder)
        return ft_modules

    def create_optimizers_and_schedulers(self):
        self.optimizers = []
        self.schedulers = []
        for module in self.ft_modules:
            optimizer = opt.SGD(
                module.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay,
                momentum=0.99, nesterov=True,
            )
            scheduler = PolyLRScheduler(optimizer, self.args.lr, self.args.total_epoch)
            self.optimizers.append(optimizer)
            self.schedulers.append(scheduler)

        if self.args.classify:
            optimizer_cls = opt.AdamW(
                self.model.classifier.parameters(),
                lr=self.args.cls_lr, weight_decay=self.args.cls_weight_decay,
            )
            self.optimizers.append(optimizer_cls)

    def clip_gradients(self):
        for module in self.ft_modules:
            nn.utils.clip_grad_norm_(module.parameters(), self.args.max_grad_norm)
        if self.args.classify:
            nn.utils.clip_grad_norm_(self.model.classifier.parameters(), self.args.max_grad_norm)

    # Check if optimizer has gradients (to step)
    def has_any_grad(self, optimizer):
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    return True
        return False

    def calc_loss(self, gt_msk, output_dict, cls_pred, cls_gt):
        """
        gt: ground truth mask targets
        output_dict: sam dict
        """
        total_loss = 0
        if self.args.segment:
            base_loss = self.model.sam_loss(output_dict, gt_msk.unsqueeze(1))
            base_loss = base_loss[CORE_LOSS_KEY]
            total_loss += base_loss
        if self.args.classify and self.current_epoch > self.args.start_cls_train and cls_pred is not None:
            cls_loss = self.calc_cls_loss(cls_pred, cls_gt)
            total_loss += self.args.cls_loss_weight * cls_loss

        return total_loss
    
    def setup_cls_loss(self, train_loader):
        num_classes = self.args.num_cls_classes
        class_counts = torch.zeros(num_classes)
        labels = torch.tensor(train_loader.dataset.get_all_cls_labels(), dtype=torch.long)
        class_counts = torch.bincount(labels, minlength=num_classes)
        class_weights = class_counts.sum() / class_counts
        class_weights = class_weights.to(self.device)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    
    def calc_cls_loss(self, preds, gts):
        return self.ce_loss(preds, gts.unsqueeze(0))

    def save_trainer_states(self):
        os.makedirs(self.args.train_ckpt_dir, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
                "schedulers": [scheduler.state_dict() for scheduler in self.schedulers],
                "scaler": self.scaler.state_dict(),
                "epoch": self.current_epoch,
                "args": vars(self.args),
                "rng_state": capture_rng_state(),
            }, os.path.join(self.args.train_ckpt_dir, f"trainer-f{self.args.fold}.pth")
        )

    def load_model_state(self):
        """
        Used when we only want to load the model state and not the entire trainer checkpoint
        """
        print("Loading model state checkpoint....")
        model_ckpt = load_model_weights(self.args.model_ckpt_path, self.device)
        self.model.load_state_dict(model_ckpt, strict=False)

    def load_trainer_states(self):
        print("Loading last trainer checkpoint....")
        trainer_ckpt = torch.load(os.path.join(self.args.train_ckpt_dir, f"trainer-f{self.args.fold}.pth"), map_location=self.device, weights_only=True)
        self.model.load_state_dict(trainer_ckpt["model"])
        for optimizer, opt_ckpt in zip(self.optimizers, trainer_ckpt["optimizers"]):
            optimizer.load_state_dict(opt_ckpt)
        for scheduler, sch_ckpt in zip(self.schedulers, trainer_ckpt["schedulers"]):
            scheduler.load_state_dict(sch_ckpt)
            scheduler.max_steps = self.args.total_epoch # In case previous scheduler had different number of total epochs
        self.scaler.load_state_dict(trainer_ckpt["scaler"])
        self.current_epoch = trainer_ckpt["epoch"]
        if "rng_state" in trainer_ckpt:
            restore_rng_state(trainer_ckpt["rng_state"])

    def save_model(self, epoch):
        save_dest = os.path.join(self.args.model_ckpt_dir, self.args.data_key)
        ckpt_path =  os.path.join(save_dest, f"Model-f{self.args.fold}-{epoch}.pth")
        torch.save({"model": self.model.state_dict(), "args": vars(self.args), "epoch": epoch}, ckpt_path)
        print("[Saving Snapshot:]", ckpt_path)
        return ckpt_path

    def run(self, train_loader, val_loader):
        ckpt_path = None
        if self.args.validate:
            if self.args.segment:
                print("Creating validation prompt boxes...")
                val_prompts = create_bboxs(
                    loader=val_loader,
                    batch_size=self.args.batch_size,
                    bbox_noise=self.args.bbox_noise,
                    num_prompts=self.args.num_prompts,
                    prompt_slice_selection=self.args.prompt_slice_selection,
                    seed=self.args.seed,
                )
            else:
                val_prompts = None

        if self.args.classify:
            self.setup_cls_loss(train_loader)
        # Load after dataset/prompt setup so initialization does not consume the resumed RNG state.
        if self.args.resume_last_train_ckpt:
            self.load_trainer_states()
        val_losses = []
        train_losses = []
        for epoch in range(self.current_epoch + 1, self.current_epoch + 1 + self.args.run_epoch):
            if epoch > self.args.total_epoch:
                epoch -= 1
                break
            self.current_epoch = epoch
            print(f"Epoch {epoch}/{self.args.total_epoch}...")
            self.model.train()
            print(" Train phase...")
            train_loss = self.train(train_loader)
            train_losses.append(train_loss)
            print(f" epoch:{epoch} - train loss:{train_loss}")   

            if self.args.validate and epoch >= self.args.validate_start:
                self.model.eval()
                print(" Validation phase...")
                val_loss = self.validate(val_loader, val_prompts)
                val_losses.append(val_loss)
                print(f" epoch:{epoch} - val loss:{val_loss}")   
            if self.args.save_epoch_ckpt:
                ckpt_path = self.save_model(epoch)
                self.save_trainer_states()
        if self.current_epoch > 0:
            ckpt_path = self.save_model(self.current_epoch)
            self.save_trainer_states()
        return ckpt_path, train_losses, val_losses

    def validate(self, val_loader, val_prompts):
        total_loss = []
        with torch.inference_mode():  
            for i, batch in enumerate(val_loader):
                imgs = batch["data"].to(self.device)
                segs = batch["label"].to(self.device)

                batch_loss = 0
                processed_samples = 0
                for j in range(len(imgs)):
                    # print(f"  Passing sample {i*self.args.batch_size + j + 1}/{len(val_loader.dataset)}...")
                    seg = segs[j]
                    if not ((seg > 0).any(dim=(1,2))).any():
                        print(f"Skipping sample {i*self.args.batch_size + j + 1}/{len(val_loader.dataset)} due to empty segmentation!")
                        continue
                    if val_prompts is not None:
                        prompt = val_prompts[i*self.args.batch_size + j]
                        slice_idxs = prompt["slice_idxs"]
                        bboxs = prompt["bboxs"]
                        points = prompt["points"]
                        labels = prompt["labels"]
                        if len(slice_idxs) == 0:
                            print(f"Skipping sample {i*self.args.batch_size + j + 1}/{len(val_loader.dataset)} due to no prompts!")
                            continue
                    else:
                        slice_idxs = points = labels = bboxs = []
                    with torch.cuda.amp.autocast(enabled=self.args.amp_enabled, dtype=torch.bfloat16):
                        img = imgs[j]
                        output_dict, _, _, cls_pred, _ = self.model(
                            img=img,
                            prompt_idxs=slice_idxs,
                            points=points,
                            labels=labels,
                            boxs=bboxs,
                            skip_cls=self.current_epoch <= self.args.start_cls_train,
                            gt_msk=seg,
                        )
                    loss = self.calc_loss(
                        gt_msk=seg,
                        output_dict=output_dict,
                        cls_pred=cls_pred,
                        cls_gt=batch["cls_label"][j].to(self.device)
                    )
                    batch_loss += loss
                    processed_samples += 1
                if processed_samples == 0:
                    continue
                total_loss.append((batch_loss / processed_samples).item())
        return np.mean(total_loss) if total_loss else np.nan
    
    def train(self, train_loader):
        total_loss = []
        for i, batch in enumerate(train_loader):
            imgs = batch["data"].to(self.device)
            segs = batch["label"]
            for optimizer in self.optimizers:
                optimizer.zero_grad(set_to_none=True)
        
            batch_loss = 0
            processed_samples = 0
            for j in range(len(imgs)):
                # print(f"  Passing sample {i*self.args.batch_size + j + 1}/{len(train_loader.dataset)}...")
                seg = segs[j]
                if not ((seg > 0).any(dim=(1,2))).any():
                    print(f"Skipping sample {i*self.args.batch_size + j + 1}/{len(train_loader.dataset)} due to empty segmentation!")
                    continue

                ### Generate prompts ###
                slice_idxs = []
                points = labels = bboxs = None
                if self.args.segment:
                    prompt_mask = seg.numpy()
                    num_prompts = self.args.num_prompts
                    # Decide whether to split unifromly or randomly
                    if self.args.prompt_slice_selection == "uniform":
                        slice_idxs = get_eq_split_obj_slices(prompt_mask, num_slices=num_prompts)
                    elif self.args.prompt_slice_selection == "random":
                        slice_idxs = get_random_split_obj_slices(prompt_mask, num_slices=num_prompts)
                    else:
                        raise ValueError(f"Unknown prompt slice selection method: {self.args.prompt_slice_selection}")
                    if len(slice_idxs) == 0:
                        print(f"Skipping sample {i*self.args.batch_size + j + 1}/{len(train_loader.dataset)} due to no prompts!")
                        continue
                    bboxs = []
                    for slice_idx in slice_idxs:
                        bbox = generate_bbox(prompt_mask[slice_idx], noise=self.args.bbox_noise)
                        bboxs.append(bbox)
                seg = seg.to(self.device)
                with torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16):
                    img = imgs[j]
                    output_dict, _, _, cls_pred, _ = self.model(
                        img=img,
                        prompt_idxs=slice_idxs,
                        points=points if points is not None else [None] * len(slice_idxs),
                        labels=labels if labels is not None else [None] * len(slice_idxs),
                        boxs=bboxs if bboxs is not None else [None] * len(slice_idxs),
                        skip_cls=self.current_epoch <= self.args.start_cls_train,
                        gt_msk=seg,
                    )
                    loss = self.calc_loss(
                        gt_msk=seg,
                        output_dict=output_dict,
                        cls_pred=cls_pred,
                        cls_gt=batch["cls_label"][j].to(self.device)
                    )

                batch_loss += loss.detach()
                self.scaler.scale(loss).backward()
                processed_samples += 1
            if processed_samples == 0:
                continue
            total_loss.append((batch_loss / processed_samples).item())
            print("   Backward pass...")

            for optimizer in self.optimizers:
                self.scaler.unscale_(optimizer)

            if self.args.clip_gradients:
                self.clip_gradients()
            
            for optimizer in self.optimizers:
                if self.has_any_grad(optimizer):
                    self.scaler.step(optimizer)
            self.scaler.update()
        for scheduler in self.schedulers:
            scheduler.step()
        return np.mean(total_loss) if total_loss else np.nan

def train(args, device="cuda"):
    os.makedirs(os.path.join(args.model_ckpt_dir, args.data_key), exist_ok=True)
    model = Model(
        args.sam_cfg, 
        sam_checkpoint=args.sam_ckpt, 
        device=device,
        mode="train",
        use_adapters=args.use_adapters,
        adapter_freq=args.adapter_freq,
        adapter_dim=args.adapter_dim,
        bidir_prop=args.bidir_prop, 
        reset_bi=args.reset_bi, 
        ft_modules=args.ft_modules,
        multi_gpus=args.multi_gpus,
        forward_backbone_per_slice=args.forward_backbone_per_slice,
        dual_encoders=args.dual_encoders,
        segment=args.segment,
        classify=args.classify,
        num_cls_classes=args.num_cls_classes,
        cls_model=args.cls_model,
    )
    trainer = Trainer(args, model=model, device=device)
    print("Loading datasets...")
    if args.validate:
        train_loader = load_dataset(
            data_key=args.data_key,
            data_dir=args.data_dir,
            split="train",
            fold=args.fold,
            in_fold=0,
            img_size=model.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            stack_mod=not args.dual_encoders,
            visualise=False,
            resize_method=args.resize_method,
            z_norm=args.z_norm,
            split_suffix=args.split_suffix,
            apply_aug=args.apply_aug,
        )
        val_loader = load_dataset(
            data_key=args.data_key,
            data_dir=args.data_dir,
            split="val",
            fold=args.fold,
            in_fold=0,
            img_size=model.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            stack_mod=not args.dual_encoders,
            visualise=False,
            resize_method=args.resize_method,
            z_norm=args.z_norm,
            split_suffix=args.split_suffix,
            apply_aug=False,
        )
    else:
        train_loader = load_dataset(
            data_key=args.data_key,
            data_dir=args.data_dir,
            split="train",
            fold=args.fold,
            img_size=model.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            stack_mod=not args.dual_encoders,
            visualise=False,
            resize_method=args.resize_method,
            z_norm=args.z_norm,
            split_suffix=args.split_suffix,
            apply_aug=args.apply_aug,
        )
        val_loader = None
    print("Start training...")
    ckpt_path, train_losses, val_losses, = trainer.run(train_loader=train_loader, val_loader=val_loader)
    return ckpt_path, train_losses, val_losses

if __name__ == "__main__":
    args, device = setup_env()
    train(args, device)