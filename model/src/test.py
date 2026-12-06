import torch
import numpy as np
from .utils.metrics import dice, iou, hd, precision, recall
from .modeling.model import Model
from .dataset.datasets import load_dataset
from .utils.prompting import create_bboxs
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss

def init_seg_metrics():
    metrics = {}
    metrics["dice"] = []
    metrics["iou"] = []
    metrics["hd"] = []
    metrics["recall"] = []
    metrics["precision"] = []
    metrics["fail_num"] = []
    
    return metrics

def calc_seg_metrics(gt, pred, metrics=None, pred_spacing=None, sample_num=None):
    if metrics is None:
        metrics = init_seg_metrics()

    hd_calc = hd(gt, pred, pred_spacing=pred_spacing)
    if hd_calc == np.inf:
        # This almost always means that the predicted segmentation is empty...
        print("Failed to calculate HD!")
        metrics["fail_num"].append(sample_num)
    else:    
        metrics["dice"].append(dice(gt, pred))
        metrics["iou"].append(iou(gt, pred))
        metrics["hd"].append(hd_calc)
        metrics["recall"].append(recall(gt, pred))
        metrics["precision"].append(precision(gt, pred))

    return metrics

def calc_cls_metrics(gts, preds):
    metrics = {}
    pred_labels = preds.argmax(axis=1)
    num_classes = preds.shape[1]
    if num_classes == 2:
        preds = preds[:, 1]

    metrics["accuracy"] = accuracy_score(gts, pred_labels)
    if num_classes >= 5:
        top5_preds = np.argpartition(preds, -5, axis=1)[:, -5:]
        metrics["top5_accuracy"] = np.mean(np.any(top5_preds == np.asarray(gts).reshape(-1, 1), axis=1))
    if num_classes >= 10:
        top10_preds = np.argpartition(preds, -10, axis=1)[:, -10:]
        metrics["top10_accuracy"] = np.mean(np.any(top10_preds == np.asarray(gts).reshape(-1, 1), axis=1))
    metrics["balanced_accuracy"] = balanced_accuracy_score(gts, pred_labels)
    metrics["precision"] = precision_score(gts, pred_labels, average="macro", zero_division=0)
    metrics["recall"] = recall_score(gts, pred_labels, average="macro", zero_division=0)
    metrics["f1"] = f1_score(gts, pred_labels, average="macro", zero_division=0)
    metrics["ce"] = log_loss(gts, preds, labels=np.arange(num_classes))
    metrics["auc"] = roc_auc_score(gts, preds, multi_class="ovr", average="macro")

    return metrics

def test(args, ckpt=None, agg=False, constant_noise=False, test_loader=None, test_prompts=None, device="cuda"):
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
        segment=args.segment,
        classify=args.classify,
        num_cls_classes=args.num_cls_classes,
        cls_model=args.cls_model,
    )
    if ckpt is not None:
        model.load_state_dict(ckpt, strict=True)
    model.eval()

    batch_size = 1  # Evaluate one sample at a time without changing the run configuration.

    print("Loading dataset...")
    if test_loader is None:
        test_loader = load_dataset(
            data_key=args.data_key,
            data_dir=args.data_dir,
            split="test",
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
    if args.segment:
        print("Creating prompt boxes...")
        # If test_prompts is None generate them
        if test_prompts is None:
            test_prompts = create_bboxs(
                loader=test_loader,
                batch_size=batch_size,
                bbox_noise=args.bbox_noise,
                num_prompts=args.num_prompts,
                prompt_slice_selection=args.prompt_slice_selection,
                constant_noise=constant_noise,
                seed=args.seed,
            )
    else:
        test_prompts = None
    
    seg_metrics = init_seg_metrics()
    preds = [] # Segmentation

    cls_preds = []
    cls_gts = []
    with torch.inference_mode():        
        for i, batch in enumerate(test_loader):
            imgs = batch["data"].to(device)
            segs = batch["label"].to(device)
            pred_spacing = batch["new_spacing"]
           
            print(f"Passing sample {i + 1}/{len(test_loader)}...")

            seg = segs[0]
            if not ((seg > 0).any(dim=(1,2))).any():
                print("Skipping sample due to empty segmentation!")
                seg_metrics["fail_num"].append(i+1)
                continue
            if test_prompts is not None:
                prompt = test_prompts[i]
                slice_idxs = prompt["slice_idxs"]
                bboxs = prompt["bboxs"]
                points = prompt["points"]
                labels = prompt["labels"]
                if len(slice_idxs) == 0:
                    print("Skipping sample due to no prompts!")
                    seg_metrics["fail_num"].append(i+1)
                    continue
            else:
                slice_idxs = points = labels = bboxs = []
                
            with torch.cuda.amp.autocast(enabled=args.amp_enabled, dtype=torch.bfloat16):
                img = imgs[0]
                _, pred, _, cls_pred, _ = model(
                    img=img,
                    prompt_idxs=slice_idxs,
                    points=points,
                    labels=labels,
                    boxs=bboxs,
                    gt_msk=seg,
                )

                if args.segment:
                    pred = (pred > 0.0).reshape(pred.shape[0], *pred.shape[-2:]).cpu().numpy()
                    gt = seg.cpu().numpy()
                    preds.append(pred)
                    seg_metrics = calc_seg_metrics(gt, pred, metrics=seg_metrics, pred_spacing=pred_spacing, sample_num=i+1)

                if args.classify:
                    if cls_pred is not None:
                        cls_preds.append(torch.softmax(cls_pred, dim=1).float().cpu().numpy())
                        cls_gts.append([batch["cls_label"][0].numpy()])
                    else:
                        print("Ignoring sample for CLS metrics!")

    if args.segment:
        if agg:
            for key in seg_metrics:
                if key != "fail_num":
                    seg_metrics[key] = np.mean(seg_metrics[key])
    else:
        preds = seg_metrics = None

    if args.classify:
        cls_preds = np.concatenate(cls_preds)
        cls_gts = np.concatenate(cls_gts)
        cls_metrcics = calc_cls_metrics(cls_gts, cls_preds)
    else:
        cls_metrcics = None

    return preds, seg_metrics, cls_metrcics
