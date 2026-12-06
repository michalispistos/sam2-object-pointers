import torch
from src.modeling.model import load_model_weights
from src.setup import setup_env
from src.train import train
from src.test import test

def main(args, device="cuda"):
    print(f"Fold {args.fold}...")
    # Train model
    if args.train_model:
        print(f"Training...")
        ckpt_path, train_losses, val_losses = train(args=args, device=device)
    else:
        ckpt_path = train_losses = val_losses = None
    # Evaluate
    if args.eval_model:
        if ckpt_path is None:
            if args.load_model_ckpt:
                print(f"Loading {args.model_ckpt_path}...")
                ckpt = load_model_weights(args.model_ckpt_path, device)
            else:
                ckpt = None
        else:
            ckpt = load_model_weights(ckpt_path, device)
        print(f"Testing...")
        preds, seg_metrics, cls_metrics = test(args=args, ckpt=ckpt, agg=True, device=device)
    else:
        preds = seg_metrics = cls_metrics = None

    return preds, train_losses, val_losses, seg_metrics, cls_metrics
    
if __name__ == "__main__":
    args, device = setup_env()
    try:
        preds, train_losses, val_losses, seg_metrics, cls_metrics = main(args, device)
        print("Progressive train losses:", train_losses)
        print("Progressive val losses:", val_losses)
        print("SEG Metrics:", seg_metrics)
        print("CLS metrics:", cls_metrics)
    except torch.cuda.OutOfMemoryError:
        print("Out of Memory Error:")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} Memory Summary:")
            print(torch.cuda.memory_summary(i))
        raise