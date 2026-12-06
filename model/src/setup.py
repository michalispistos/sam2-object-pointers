import argparse
import torch
from .utils.randomness import set_seed


def setup_env(add_arguments=None):
    def str_to_bool(value):
        return value.lower() in ["true", "1", "yes"]

    parser = argparse.ArgumentParser(description="Model configuration")

    # Data
    parser.add_argument("--dataset_type", default="petct", choices=["petct", "natural2d"], help="Input dataset pipeline; natural2d uses one RGB encoder and forward-only processing.")
    parser.add_argument("--data_key", default=None, type=str, help="Dataset key, e.g. autopet_f0, hecktor_f0, or fewshot.")
    parser.add_argument("--data_dir", default="../public_data/FDG-PET-CT-Lesions", type=str, help="Dataset directory containing a saved split.")
    parser.add_argument("--fold", default=0, type=int, help="Outer fold; must match data_key when the key includes a fold.")
    parser.add_argument("--split_suffix", default="_final", type=str, help="Load split<SUFFIX>.pkl from data_dir.")
    parser.add_argument("--resize_method", default="resize", choices=["resize", "pad_crop"], help="Volume resize method.")
    parser.add_argument("--z_norm", default="3d", choices=["3d", "2d"], help="Volume or slice z-score normalization for z-score datasets.")
    parser.add_argument("--apply_aug", default=True, type=str_to_bool, help="Apply training augmentation.")
    parser.add_argument("--num_workers", default=1, type=int, help="Data-loader workers; 0 loads data in the main process.")

    # Model
    parser.add_argument("--sam_cfg", default="sam2/sam2_hiera_b+_train.yaml", type=str, help="SAM 2 config.")
    parser.add_argument("--sam_ckpt", default="src/modeling/sam2/checkpoints/sam2/sam2_hiera_base_plus.pt", type=str, help="Pretrained SAM 2 checkpoint.")
    parser.add_argument("--segment", default=True, type=str_to_bool, help="Perform segmentation.")
    parser.add_argument("--use_adapters", default=True, type=str_to_bool, help="Use trainable encoder adapters.")
    parser.add_argument("--adapter_freq", default=12, type=int, help="Blocks between adapters in the second half of the encoder.")
    parser.add_argument("--adapter_dim", default=64, type=int, help="Adapter projection dimension.")
    parser.add_argument("--ft_modules", nargs="*", default=["sam_mask_decoder", "sam_prompt_encoder"], help="SAM 2 modules to fine-tune.")
    parser.add_argument("--dual_encoders", default=True, type=str_to_bool, help="Use separate PET and CT encoders.")
    parser.add_argument("--bidir_prop", default=True, type=str_to_bool, help="Propagate segmentation in both slice directions.")
    parser.add_argument("--reset_bi", default=True, type=str_to_bool, help="Reset memory between propagation directions.")
    parser.add_argument("--forward_backbone_per_slice", default=False, type=str_to_bool, help="Compute backbone features as each slice is tracked during segmentation.")

    # Training and evaluation
    parser.add_argument("--train_model", default=True, type=str_to_bool, help="Train the model.")
    parser.add_argument("--eval_model", default=True, type=str_to_bool, help="Evaluate on the outer test fold.")
    parser.add_argument("--run_epoch", default=20, type=int, help="Number of epochs to run in this invocation.")
    parser.add_argument("--total_epoch", default=-1, type=int, help="Total epoch limit and learning-rate schedule length; -1 uses run_epoch.")
    parser.add_argument("--batch_size", default=8, type=int, help="Training and validation batch size.")
    parser.add_argument("--lr", default=1e-2, type=float, help="Initial SGD learning rate for fine-tuned SAM 2 modules and adapters.")
    parser.add_argument("--weight_decay", default=3e-5, type=float, help="SGD weight decay for fine-tuned SAM 2 modules and adapters.")
    parser.add_argument("--validate", default=True, type=str_to_bool, help="Use inner fold 0 for training and validation.")
    parser.add_argument("--validate_start", default=100, type=int, help="First epoch to evaluate validation loss, when validation is enabled.")
    parser.add_argument("--clip_gradients", default=True, type=str_to_bool, help="Clip gradient norms before optimizer steps.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Maximum gradient norm.")

    # Checkpoints
    parser.add_argument("--model_ckpt_dir", default="ckpts", type=str, help="Output directory for model checkpoints.")
    parser.add_argument("--save_epoch_ckpt", default=True, type=str_to_bool, help="Save model and trainer checkpoints after every epoch.")
    parser.add_argument("--load_model_ckpt", default=False, type=str_to_bool, help="Load model weights for a new fine-tuning run or evaluation.")
    parser.add_argument("--model_ckpt_path", default="", type=str, help="Path to the model weights to load.")
    parser.add_argument("--resume_last_train_ckpt", default=False, type=str_to_bool, help="Resume the saved trainer state, including RNG state when available.")
    parser.add_argument("--train_ckpt_dir", default="trainer_ckpts", type=str, help="Directory for saving and resuming trainer-f<FOLD>.pth.")

    # Prompting
    parser.add_argument("--bbox_noise", default=0.1, type=float, help="Maximum outward box-edge noise as a fraction of box width or height.")
    parser.add_argument("--num_prompts", default=1, type=int, help="Maximum number of tumour slices to prompt, with one box per slice.")
    parser.add_argument("--prompt_slice_selection", default="uniform", choices=["uniform", "random"], help="How to select prompted tumour slices.")

    # Classification
    parser.add_argument("--classify", default=False, type=str_to_bool, help="Perform classification.")
    parser.add_argument("--cls_model", default="obj_ptr", choices=["embedding", "obj_ptr"], help="Representation used by the model classifier.")
    parser.add_argument("--num_cls_classes", default=3, type=int, help="Number of classification classes; 3 for AutoPET, 2 for HECKTOR, 1000 for fewshot.")
    parser.add_argument("--cls_loss_weight", default=1.0, type=float, help="Classification loss weight.")
    parser.add_argument("--start_cls_train", default=0, type=int, help="Epochs before enabling classification loss; 0 starts at epoch 1.")
    parser.add_argument("--cls_lr", default=1e-3, type=float, help="AdamW learning rate for the model classifier.")
    parser.add_argument("--cls_weight_decay", default=1e-2, type=float, help="AdamW weight decay for the model classifier.")

    # Runtime
    parser.add_argument("--seed", default=1024, type=int, help="Random seed for training and evaluation prompts.")
    parser.add_argument("--amp_enabled", default=True, type=str_to_bool, help="Enable gradient scaling and mixed precision for validation/evaluation.")
    parser.add_argument("--scaler_init_scale", default=512.0, type=float, help="Initial gradient scale when AMP is enabled.")
    parser.add_argument("--multi_gpus", default=True, type=str_to_bool, help="Distribute model components over up to three available GPUs.")

    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args()
    if args.dataset_type == "natural2d":
        args.dual_encoders = False
        args.bidir_prop = False
    if args.total_epoch == -1:
        args.total_epoch = args.run_epoch
    set_seed(args.seed)

    print(f"Number of available GPUs: {torch.cuda.device_count()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    return args, device
