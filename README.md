# Beyond the Encoder: Segmentation Object Pointers as Transferable Tumour Representations

We investigate whether SAM 2 object pointers can serve as transferable object-level representations for downstream tumour prediction in PET/CT imaging. These representations emerge through object-conditioned segmentation and provide an alternative to conventional image-encoder features.

![Framework overview](assets/framework.png)

The visualisations compare Grad-CAM explanations from a conventional image encoder with attention maps from our object-pointer representations. Object-pointer representations remain spatially centred around the tumour, while conventional encoder activations show more variable localisation.

![Attention and Grad-CAM visualisations](assets/vis_attn.png)

## Installation

The project is set up for Python 3.10.8 with CUDA 12.1. From the repository root, install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

The model uses the SAM 2 Hiera Base+ checkpoint. Download it separately and place it at `model/src/modeling/sam2/checkpoints/sam2/sam2_hiera_base_plus.pt`, or pass its location with `--sam_ckpt`. The default configuration is `sam2/sam2_hiera_b+_train.yaml`, adapted from the original SAM 2 configuration. Please contact the authors for trained checkpoints.

## Data preparation

The raw datasets are available from [FDG-PET-CT-Lesions on TCIA](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/), the [HECKTOR 2022 challenge](https://hecktor.grand-challenge.org/), and [FSS-1000](https://github.com/HKUSTCV/FSS-1000).

After downloading a dataset, run its preprocessing script from the repository root and pass the raw data directory:

```bash
python preprocessing/preprocess_fdg_pet_ct_lesions.py \
    --data-dir /path/to/FDG-PET-CT-Lesions
```
```bash
python preprocessing/preprocess_hecktor.py \
    --data-dir /path/to/HECKTOR2022
```

For FDG-PET-CT-Lesions, the directory passed with `--data-dir` must contain `Clinical-Metadata-FDG-PET_CT-Lesions.csv` and `subjects/`. For HECKTOR, it must contain `imagesTr/`, `labelsTr/`, `hecktor2022_endpoint.csv`, and `hecktor2022_clinical_info.csv`. Each script creates `PET/`, `CT/`, and `labels/` output folders.

For FSS-1000 (the few-shot natural-image dataset), place category folders under `<data_dir>/raw/` and run:

```bash
python preprocessing/preprocess_fewshot.py \
    --data-dir <data_dir>
```

This creates `images/<class>/` and binary `labels/<class>/`, recreating the prepared folders on rerun.

Use the supplied `split_final.pkl` files for our exact data splits:

* `public_data/FDG-PET-CT-Lesions/split_final.pkl`
* `public_data/HECKTOR2022/split_final.pkl`
* `public_data/fewshot_data/split_final.pkl`

For FSS-10, use `public_data/fewshot_data/split_10c.pkl`.

To create your own splits, run `model/src/dataset/utils/split.py` with the appropriate arguments (see `--help`).

To calculate foreground intensity statistics for each PET/CT fold, run:

```bash
python preprocessing/calculate_dataset_statistics.py \
    --data-dir /path/to/FDG-PET-CT-Lesions
```
```bash
python preprocessing/calculate_dataset_statistics.py \
    --data-dir /path/to/HECKTOR2022
```

The `--data_key` argument, defined in `model/src/setup.py`, selects the dataset settings: `autopet_f0` through `autopet_f4` for FDG-PET-CT-Lesions, `autopet_z_f0` through `autopet_z_f4` for its per-image z-score variant, `hecktor_f0` through `hecktor_f4` for HECKTOR 2022, and `fewshot` for natural images. Use `--dataset_type petct` (the default) for PET/CT or `--dataset_type natural2d` for natural images.

## Training and evaluation

Run commands from `model/`. See `src/setup.py` for all options and defaults. To evaluate a saved checkpoint without training, add `--train_model false --load_model_ckpt true --model_ckpt_path <model_ckpt>`.

For segmentation training:

```bash
python -m src.main \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --segment true \
    --classify false \
    --run_epoch 20
```

PET/CT defaults enable adapters, separate encoders, and bidirectional propagation. Box prompts use ground-truth masks. For 2D natural-image segmentation, use one RGB encoder and forward-only processing.

For z-score segmentation, use a z-score dataset key (e.g. `autopet_z_f<FOLD>`) in the segmentation command, with:

| Normalization | Arguments |
| --- | --- |
| 3D (per volume) | `--z_norm 3d` |
| 2D (per slice) | `--z_norm 2d` |

For classification, use 3 classes for AutoPET, 2 for HECKTOR, 1000 for FSS-1000, or 10 for FSS-10.

For Encoder + CNN classification:

```bash
python -m src.main \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --segment false \
    --classify true \
    --cls_model embedding \
    --num_cls_classes <num_classes> \
    --load_model_ckpt true \
    --model_ckpt_path <segmentation-checkpoint> \
    --run_epoch 20
```

For object-pointer task classification:

```bash
python -m src.main \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --segment true \
    --classify true \
    --cls_model obj_ptr \
    --num_cls_classes <num_classes> \
    --load_model_ckpt true \
    --model_ckpt_path <segmentation-checkpoint> \
    --run_epoch 20
```

To resume training, use the original model arguments and add `--resume_last_train_ckpt true --train_ckpt_dir <trainer-checkpoint-directory>`.

## Feature extraction and classification probes

Run radiomics from the repository root:

```bash
python -m baselines.radiomics \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --num_cls_classes <num_classes> \
    --save_radio_path <radiomics-directory> \
    --save_radio_splits <true_or_false>
```

Run object-pointer extraction and combined features from `model/`:

```bash
python -m src.features.obj_ptrs \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --num_cls_classes <num_classes> \
    --model_ckpt_path <segmentation-checkpoint> \
    --save_obj_ptr_path <pointer-directory> \
    --save_obj_ptr_splits <true_or_false>
```

```bash
python -m src.features.combined_features \
    --obj_ptr_dir <pointer-directory> \
    --radiomics_dir <radiomics-directory> \
    --fold <fold> \
    --num_classes <num_classes> \
    --save_path <combined-directory>
```

Features are stored under `f<fold>/` in the chosen output directory. Set probe hyperparameters in `train_test_model()` in each feature script.

The [DINOv3](https://github.com/facebookresearch/dinov3) baseline is described in the paper. Please contact the authors with any questions about the DINOv3 experiments.

## Analysis

Run these commands from `model/`. Dataset options are defined in `src/setup.py` and can be overridden through command-line arguments.

```bash
python -m src.analysis.gradcam \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --num_cls_classes <num_classes> \
    --load_model_ckpt true \
    --model_ckpt_path <encoder-classification-checkpoint>
```

```bash
python -m src.analysis.ptr_attn \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --load_model_ckpt true \
    --model_ckpt_path <segmentation-checkpoint>
```

```bash
python -m src.analysis.ptr_umap \
    --ptr_path <ptr_path> \
    --labels_path <labels_path> \
    --knn_k <knn_k>
```

```bash
python -m src.analysis.pcc \
    --obj_ptr_dir <pointer-directory> \
    --rad_dir <radiomics-directory>
```

```bash
python -m src.analysis.cca \
    --obj_dir <pointer-directory> \
    --rad_dir <radiomics-directory>
```

```bash
python -m src.analysis.augmentation_robustness \
    --data_key <data_key> \
    --data_dir <data_dir> \
    --fold <fold> \
    --model_ckpt_path <segmentation-checkpoint>
```

## Acknowledgements

This project builds on [Segment Anything Model 2 (SAM 2)](https://github.com/facebookresearch/sam2).
