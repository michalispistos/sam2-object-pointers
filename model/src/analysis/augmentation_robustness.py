"""Evaluate object-pointer robustness under the paper's input perturbations."""

import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ..setup import setup_env
from ..utils.prompting import generate_bbox

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

METHODS = ("pointer_pred", "dino_256_mean")
METRICS = ("cosine", "retrieval_top1")


def get_case(batch):
    data = batch["data"][0]
    mask = batch["label"][0]
    if hasattr(data, "as_tensor"):
        data = data.as_tensor()
    if hasattr(mask, "as_tensor"):
        mask = mask.as_tensor()
    return data.float().cpu(), mask.cpu()


def undo_normalization(data, stats):
    raw = data.clone()
    for modality, (mean, std) in enumerate(stats):
        raw[modality] = torch.where(
            data[modality] != 0,
            data[modality] * std + mean,
            torch.zeros_like(data[modality]),
        )
    return raw


def restore_normalization(raw, stats):
    normalized = raw.clone()
    for modality, (mean, std) in enumerate(stats):
        normalized[modality] = torch.where(
            raw[modality] != 0,
            (raw[modality] - mean) / max(std, 1e-8),
            torch.zeros_like(raw[modality]),
        )
    return normalized


def draw_params(mode, args, rng):
    if mode == "spatial":
        return {
            "degrees": float(rng.uniform(-args.max_degrees, args.max_degrees)),
            "shift_x": float(rng.uniform(-args.max_shift, args.max_shift)),
            "shift_y": float(rng.uniform(-args.max_shift, args.max_shift)),
        }
    return {
        "pet_gain": float(rng.uniform(1 - args.max_gain, 1 + args.max_gain)),
        "ct_gain": float(rng.uniform(1 - args.max_gain, 1 + args.max_gain)),
        "noise_std": args.noise_std,
    }


def augment(data, mask, mode, params, seed, stats):
    """Augment before fixed-stat normalization, with one transform per volume."""
    raw = undo_normalization(data, stats)
    if mode == "spatial":
        angle = math.radians(params["degrees"])
        theta = torch.tensor([
            [math.cos(angle), -math.sin(angle), -2 * params["shift_x"]],
            [math.sin(angle), math.cos(angle), -2 * params["shift_y"]],
        ], dtype=raw.dtype)
        modalities, depth, channels, height, width = raw.shape
        flat = raw.reshape(modalities * depth, channels, height, width)
        image_grid = F.affine_grid(
            theta[None].expand(len(flat), -1, -1),
            flat.shape,
            align_corners=False,
        )
        changed = F.grid_sample(
            flat,
            image_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(raw.shape)
        mask_input = mask.float()[:, None]
        mask_grid = F.affine_grid(
            theta[None].expand(depth, -1, -1),
            mask_input.shape,
            align_corners=False,
        )
        changed_mask = F.grid_sample(
            mask_input,
            mask_grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )[:, 0]
        return restore_normalization(changed, stats), changed_mask.to(mask.dtype)

    changed = raw.clone()
    for modality, name in enumerate(("pet", "ct")):
        generator = torch.Generator().manual_seed(seed + modality)
        noise = torch.randn(
            (raw.shape[1], 1, *raw.shape[-2:]),
            generator=generator,
            dtype=raw.dtype,
        )
        foreground = raw[modality, :, :1] != 0
        changed[modality] = torch.where(
            foreground,
            raw[modality] * params[f"{name}_gain"]
            + params["noise_std"] * stats[modality][1] * noise,
            torch.zeros_like(raw[modality]),
        )
    return restore_normalization(changed, stats), mask.clone()


def load_models(args, device, dataset):
    from ..modeling.model import Model, load_model_weights

    sam = Model(
        args.sam_cfg,
        sam_checkpoint=args.sam_ckpt,
        device=device,
        mode="eval",
        use_adapters=args.use_adapters,
        adapter_freq=args.adapter_freq,
        adapter_dim=args.adapter_dim,
        ft_modules=args.ft_modules,
        bidir_prop=args.bidir_prop,
        reset_bi=args.reset_bi,
        multi_gpus=args.multi_gpus,
        forward_backbone_per_slice=args.forward_backbone_per_slice,
        dual_encoders=args.dual_encoders,
        segment=True,
        classify=False,
    )
    weights = load_model_weights(args.model_ckpt_path, device="cpu")
    sam.load_state_dict(weights, strict=False)
    sam.eval()

    models = {"sam": sam}
    sizes = {"sam": sam.image_size}
    checkpoints = {}
    if args.include_dino:
        from omegaconf import OmegaConf
        from baselines.dinov3.extract_petct_cls import final_teacher, load_teacher
        from dinov3.configs import get_default_config

        cfg = OmegaConf.merge(
            get_default_config(),
            OmegaConf.load("../baselines/dinov3/configs/petct_vitb16_adapt.yaml"),
        )
        run_root = os.path.join("../outputs/dino_runs", dataset)
        checkpoints = {
            "pet": args.dino_pet_checkpoint,
            "ct": args.dino_ct_checkpoint,
        }
        models["dino"] = {}
        for name, path in checkpoints.items():
            if not path:
                path = final_teacher(os.path.join(run_root, name, f"pre_f{args.fold}"))
                checkpoints[name] = path
            models["dino"][name] = load_teacher(path, cfg, device)
        sizes["dino"] = cfg.crops.global_crops_size
    return models, checkpoints, sizes


@torch.inference_mode()
def sam_features(model, data, mask, prompt_slices, prompt_seed, args, device):
    from ..features.obj_ptrs import select_tumour_pointers

    rng = np.random.default_rng(prompt_seed)
    mask_array = mask.numpy()
    boxes = []
    for index in prompt_slices:
        boxes.append(generate_bbox(mask_array[index], noise=args.bbox_noise, rng=rng))
    if any(box is None for box in boxes):
        return {}
    if model.dual_encoders:
        model_input = data
    else:
        model_input = torch.stack((data[0, :, 0], data[1, :, 0], data[1, :, 0]), dim=1)
    with torch.cuda.amp.autocast(enabled=args.amp_enabled, dtype=torch.bfloat16):
        _, prediction, _, _, pointers = model(
            img=model_input.to(device),
            prompt_idxs=prompt_slices,
            points=[None] * len(boxes),
            labels=[None] * len(boxes),
            boxs=boxes,
        )
    pointers = select_tumour_pointers(pointers, prediction, mask).float()
    if not len(pointers):
        return {}
    return {"pointer_pred": pointers.mean(dim=0).cpu().numpy()}


@torch.inference_mode()
def dino_features(models, data, mask, batch_size, device):
    from baselines.dinov3.extract_petct_cls import mean_representation

    tumour_slices = (mask > 0).any(dim=(-2, -1))
    if not bool(tumour_slices.any()):
        return {}
    modality_means = []
    for modality, name in enumerate(("pet", "ct")):
        model, head, _ = models[name]
        modality_means.append(
            mean_representation(model, head, data[modality, tumour_slices], batch_size, device)
        )
    return {"dino_256_mean": np.stack(modality_means).mean(axis=0)}


def extract_features(models, data, masks, prompt_slices, prompt_seed, args, device):
    vectors = sam_features(
        models["sam"], data["sam"], masks["sam"], prompt_slices, prompt_seed, args, device
    )
    if "dino" in models:
        vectors.update(
            dino_features(models["dino"], data["dino"], masks["dino"], args.dino_batch_size, device)
        )
    return vectors


def score_robustness(baselines, trials):
    """Score each perturbed vector against the original subjects in its fold."""
    rows = []
    for method in METHODS:
        originals = []
        for entry in baselines:
            if method in entry["features"]:
                originals.append((entry["patient"], entry["features"][method]))
        if not originals:
            continue
        patients = [patient for patient, _ in originals]
        matrix = np.stack([vector for _, vector in originals]).astype(np.float64)
        usable = np.isfinite(matrix).all(axis=1) & (np.linalg.norm(matrix, axis=1) > 1e-12)
        if not usable.any():
            continue
        patients = [patient for patient, keep in zip(patients, usable) if keep]
        original_unit = matrix[usable]
        norms = np.linalg.norm(original_unit, axis=1, keepdims=True)
        original_unit = original_unit / np.maximum(norms, 1e-12)
        for trial in trials:
            if trial["patient"] not in patients or method not in trial["features"]:
                continue
            vector = trial["features"][method].astype(np.float64)
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or norm <= 1e-12:
                continue
            similarity = original_unit @ (vector / norm)
            identity = patients.index(trial["patient"])
            rows.append({
                "patient": trial["patient"],
                "path": trial["path"],
                "mode": trial["mode"],
                "draw": trial["draw"],
                "method": method,
                "cosine": float(similarity[identity]),
                "retrieval_top1": int(np.argmax(similarity) == identity),
                "parameters": json.dumps(trial["parameters"], sort_keys=True),
            })
    return rows


def summarize_robustness(rows):
    summary = []
    groups = sorted({(row["mode"], row["method"]) for row in rows})
    for mode, method in groups:
        group = [row for row in rows if row["mode"] == mode and row["method"] == method]
        summary.append({
            "mode": mode,
            "method": method,
            "pairs": len(group),
            "patients": len({row["patient"] for row in group}),
            "mean_cosine": float(np.mean([row["cosine"] for row in group])),
            "sd_cosine": float(np.std([row["cosine"] for row in group])),
            "retrieval_top1_rate": float(np.mean([row["retrieval_top1"] for row in group])),
        })
    return summary


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(args, device):
    from ..dataset.datasets import load_dataset
    from ..utils.prompting import get_eq_split_obj_slices, get_random_split_obj_slices

    dataset = args.data_key.split("_")[0]
    models, checkpoints, sizes = load_models(args, device, dataset)
    loaders = {}
    for name, size in sizes.items():
        loaders[name] = load_dataset(
            data_key=args.data_key,
            data_dir=args.data_dir,
            split=args.split,
            fold=args.fold,
            in_fold=None if args.split == "test" else 0,
            img_size=size,
            batch_size=1,
            num_workers=args.num_workers,
            stack_mod=False,
            resize_method=args.resize_method,
            z_norm=args.z_norm,
            split_suffix=args.split_suffix,
            apply_aug=False,
            shuffle=False,
        )
    stats = loaders["sam"].dataset.stats
    num_patients = len(loaders["sam"])
    if args.max_patients is not None:
        num_patients = min(num_patients, args.max_patients)
    baselines, trials = [], []

    for index, batches in enumerate(zip(*loaders.values())):
        if index >= num_patients:
            break
        path = loaders["sam"].dataset.seg_files[index]
        batches = dict(zip(loaders, batches))
        data, masks = {}, {}
        for name, batch in batches.items():
            data[name], masks[name] = get_case(batch)
        prompt_seed = args.seed + index
        if args.prompt_slice_selection == "uniform":
            prompt_slices = list(get_eq_split_obj_slices(masks["sam"].numpy(), args.num_prompts))
        else:
            prompt_slices = get_random_split_obj_slices(
                masks["sam"].numpy(), args.num_prompts, rng=np.random.default_rng(prompt_seed)
            )
        if not prompt_slices:
            print(f"Skipping {path}: no GT tumour slice for prompting")
            continue
        features = extract_features(models, data, masks, prompt_slices, prompt_seed, args, device)
        baselines.append({"patient": index, "path": path, "features": features})

        for mode_index, mode in enumerate(args.modes):
            for draw in range(args.draws):
                seed = int(
                    np.random.SeedSequence([args.seed, index, mode_index, draw]).generate_state(1)[0]
                )
                params = draw_params(mode, args, np.random.default_rng(seed))
                aug_data, aug_masks = {}, {}
                for name in data:
                    aug_data[name], aug_masks[name] = augment(
                        data[name], masks[name], mode, params, seed, stats
                    )
                features = extract_features(
                    models, aug_data, aug_masks, prompt_slices, prompt_seed, args, device
                )
                trials.append({
                    "patient": index,
                    "path": path,
                    "features": features,
                    "mode": mode,
                    "draw": draw,
                    "parameters": params,
                })
        print(f"Processed {index + 1}/{num_patients}: {path}", flush=True)

    rows = score_robustness(baselines, trials)
    output = os.path.join(args.save_path, dataset, f"f{args.fold}")
    os.makedirs(output, exist_ok=True)
    save_csv(os.path.join(output, "pair_scores.csv"), rows)
    save_csv(os.path.join(output, "summary.csv"), summarize_robustness(rows))
    metadata = {
        "arguments": vars(args),
        "sam_checkpoint": os.path.abspath(args.model_ckpt_path),
        "dino_checkpoints": {name: os.path.abspath(path) for name, path in checkpoints.items()},
    }
    with open(os.path.join(output, "metadata.json"), "w") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved {len(rows)} paired scores to {output}", flush=True)


def fold_files(dataset_dir):
    return sorted(
        path for path in glob.glob(os.path.join(dataset_dir, "f*", "pair_scores.csv"))
        if re.fullmatch(r"f\d+", os.path.basename(os.path.dirname(path)))
    )


def plot_robustness(
    results_root="../outputs/augmentation/default",
    datasets=("autopet", "hecktor"),
    show=False,
    methods=("pointer_pred",),
):
    """Plot cosine similarity and top-1 retrieval as mean ± SD across folds."""
    import matplotlib.pyplot as plt

    dataset_names = {"hecktor": "HECKTOR 2022", "autopet": "FDG-PET-CT-Lesions"}
    method_styles = {
        "pointer_pred": ("ObjPtr (Seg.)", "#0072B2", "o"),
        "dino_256_mean": ("DINOv3 (CLS)", "#E69F00", "s"),
    }
    method_styles = {method: method_styles[method] for method in methods}
    mode_names = {"spatial": "Spatial", "intensity": "Intensity/noise"}
    metric_names = {
        "cosine": "Cosine similarity to original",
        "retrieval_top1": "Top-1 retrieval accuracy",
    }
    n_panels = len(METRICS) * len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.7 * n_panels, 4.0), squeeze=False)
    axes = axes.reshape(len(METRICS), len(datasets))
    report, legend_handles = [], {}
    for column, dataset in enumerate(datasets):
        files = fold_files(os.path.join(results_root, dataset))
        # Average repeated draws per patient before computing fold means.
        draws_by_patient = defaultdict(list)
        for path in files:
            fold = os.path.basename(os.path.dirname(path))
            with open(path, newline="") as file:
                for row in csv.DictReader(file):
                    if row["method"] not in methods or row["mode"] not in mode_names:
                        continue
                    for metric in METRICS:
                        value = float(row[metric])
                        if np.isfinite(value):
                            key = (fold, row["mode"], row["method"], row["patient"], metric)
                            draws_by_patient[key].append(value)
        scores_by_fold = defaultdict(list)
        for (fold, mode, method, _, metric), values in draws_by_patient.items():
            scores_by_fold[(fold, mode, method, metric)].append(float(np.mean(values)))
        modes = [mode for mode in mode_names if any(key[1] == mode for key in scores_by_fold)]
        for row_index, metric in enumerate(METRICS):
            ax = axes[row_index, column]
            for x, mode in enumerate(modes):
                for index, (method, style) in enumerate(method_styles.items()):
                    label, color, marker = style
                    groups = []
                    for path in files:
                        fold = os.path.basename(os.path.dirname(path))
                        groups.append(scores_by_fold[(fold, mode, method, metric)])
                    fold_values = np.asarray([np.mean(group) for group in groups])
                    mean = float(fold_values.mean())
                    sd = None
                    if len(files) > 1:
                        sd = float(fold_values.std(ddof=1))
                    xpos = x + 0.2 * (index - (len(methods) - 1) / 2)
                    lower_bound = -1.0 if metric == "cosine" else 0.0
                    low = max(lower_bound, mean - (sd or 0.0))
                    high = min(1.0, mean + (sd or 0.0))
                    handle = ax.errorbar(
                        xpos,
                        mean,
                        yerr=[[max(0.0, mean - low)], [max(0.0, high - mean)]],
                        fmt=marker,
                        color=color,
                        capsize=3,
                        markersize=6,
                    )
                    legend_handles[method] = (handle, label)
                    if len(files) > 1:
                        ax.scatter(
                            np.full(len(files), xpos),
                            fold_values,
                            color=color,
                            alpha=0.3,
                            s=18,
                        )
                    report.append({
                        "dataset": dataset,
                        "mode": mode,
                        "method": method,
                        "metric": metric,
                        "mean": mean,
                        "sd_between_folds": sd,
                        "folds": len(files),
                        "patients": sum(len(group) for group in groups),
                    })
            ax.set_title(f"{dataset_names[dataset]}\n{metric_names[metric]}", fontsize=12, pad=8)
            ax.set_xticks(range(len(modes)), [mode_names[mode] for mode in modes])
            ax.set_xlim(-0.3, len(modes) - 0.7)
            ax.tick_params(axis="both", labelsize=11)
            ax.grid(axis="y", alpha=0.25)

    # Share numeric ranges within each metric, as in the paper figure.
    for metric, row_axes in zip(METRICS, axes):
        lower = min(ax.get_ylim()[0] for ax in row_axes)
        if metric == "cosine":
            limits = (max(-1.01, np.floor((lower - 0.03) * 20) / 20), 1.01)
        else:
            limits = (-0.02, 1.02)
        for column, ax in enumerate(row_axes):
            ax.set_ylim(*limits)
            if column:
                ax.tick_params(axis="y", left=False, labelleft=False)
    handles, labels = zip(*(legend_handles[method] for method in methods))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.85), w_pad=0.4)
    name = "robustness_metrics"
    if len(datasets) == 1:
        name += f"_{datasets[0]}"
    if "dino_256_mean" in methods:
        name += "_objptr_dino"
    else:
        name += "_objptr"
    for suffix in ("pdf", "png"):
        output = os.path.join(results_root, f"{name}.{suffix}")
        fig.savefig(output, bbox_inches="tight", dpi=300)
        print(f"Saved {output}")
    output = os.path.join(results_root, f"{name}.csv")
    save_csv(output, report)
    print(f"Saved {output}")
    if show:
        plt.show()
    plt.close(fig)


def add_arguments(parser):
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--modes", nargs="+", choices=("spatial", "intensity"),
                        default=("spatial", "intensity"))
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--max_patients", type=int)
    parser.add_argument("--max_degrees", type=float, default=10.0,
                        help="Maximum rotation angle in degrees (paper: 10).")
    parser.add_argument("--max_shift", type=float, default=0.02,
                        help="Maximum translation as a fraction of width/height (paper: 0.02).")
    parser.add_argument("--max_gain", type=float, default=0.05,
                        help="Maximum intensity gain deviation from 1 (paper: 0.05).")
    parser.add_argument("--noise_std", type=float, default=0.05,
                        help="Gaussian noise SD in normalized image units (paper: 0.05).")
    parser.add_argument("--include_dino", action="store_true", help="Include the DINOv3 baseline.")
    parser.add_argument("--dino_pet_checkpoint")
    parser.add_argument("--dino_ct_checkpoint")
    parser.add_argument("--dino_batch_size", type=int, default=8)
    parser.add_argument("--save_path", default="../outputs/augmentation/default")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=("autopet", "hecktor"),
                        default=("autopet", "hecktor"))


def main():
    args, device = setup_env(add_arguments)
    methods = METHODS if args.include_dino else ("pointer_pred",)
    if args.plot_only:
        plot_robustness(args.save_path, args.datasets, methods=methods)
        return
    # DINOv3 uses float32; SAM controls its own AMP context.
    with torch.autocast(device_type="cuda", enabled=False):
        run_experiment(args, device)
    plot_robustness(args.save_path, (args.data_key.split("_")[0],), methods=methods)


if __name__ == "__main__":
    main()
