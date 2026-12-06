import torch
import numpy as np
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score
from torch.utils.data import Dataset, DataLoader
from ..utils.randomness import set_seed

class PointerDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)
        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y)
        return x.float(), y.long()
    
class CLSProbe(nn.Module):
    def __init__(self, enc_dim=256, p_drop=0.0, num_classes=3):
        super().__init__()
        self.agg = "mean"
        self.rep_norm = nn.LayerNorm(enc_dim)
        self.dropout = nn.Dropout(p_drop)
        self.classifier = nn.Linear(enc_dim, num_classes)

    def pool(self, x, mask=None):
        if self.agg == "mean":
            if mask is None:
                return x.mean(dim=1)
            mask_f = mask.unsqueeze(-1).float()
            return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        
    def forward(self, x, mask=None):
        if x.dim() == 2:
            # Already pooled
            rep = x
        elif x.dim() == 3:
            rep = self.pool(x, mask)
        rep = self.rep_norm(rep)
        rep = self.dropout(rep)
        logits = self.classifier(rep)
        return logits

def fit_cls_probe(
        X_train,
        y_train,
        X_test,
        y_test,
        num_classes=3,
        batch_size=8,
        lr=1e-2,
        weight_decay=1e-4,
        epochs=100,
        p_drop=0.0,
        device="cuda",
        seed=1024,
    ):
    """
    Train a simple classifier using saved representations
    """
    set_seed(seed)

    def pad_collate(batch):
        xs, ys = zip(*batch)
        y = torch.stack(ys)

        if xs[0].dim() == 1:
            x = torch.stack(xs)
            mask = None
            return x, mask, y

        lengths = [x.size(0) for x in xs]
        d = xs[0].size(-1)
        max_n = max(lengths)

        x_pad = xs[0].new_zeros(len(xs), max_n, d)
        mask = torch.zeros(len(xs), max_n, dtype=torch.bool)

        for i, x in enumerate(xs):
            n = x.size(0)
            x_pad[i, :n] = x
            mask[i, :n] = True

        return x_pad, mask, y
 
    train_ds = PointerDataset(X_train, y_train)
    test_ds = PointerDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=pad_collate
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=pad_collate
    )

    enc_dim = X_train[0].shape[-1]
    model = CLSProbe(enc_dim=enc_dim, p_drop=p_drop, num_classes=num_classes).to(device)

    # Class weighting - Loss
    class_counts = torch.zeros(num_classes)
    for _, _, y in train_loader:
        class_counts += torch.bincount(y.long(), minlength=num_classes)
    class_weights = class_counts.sum() / class_counts
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    # print("Class weights:", class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in range(epochs):
        batch_loss = 0
        for x, mask, y in train_loader:
            x = x.to(device)
            if mask is not None:
                mask = mask.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = criterion(logits, y)
            batch_loss += loss.item()
            loss.backward()
            optimizer.step()

    model.eval()
    all_probs = []
    all_preds = []
    all_y = []
    with torch.no_grad():
        for x, mask, y in test_loader:
            x = x.to(device)
            if mask is not None:
                mask = mask.to(device)
            logits = model(x, mask)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(axis=1).long()

            all_probs.append(probs.float().cpu())
            all_preds.append(preds.cpu())
            all_y.append(y.cpu())

    y_prob = torch.cat(all_probs).numpy()
    if num_classes == 2:
        y_prob = y_prob[:, 1]
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_y).numpy()

    results = {}
    results["accuracy"] = accuracy_score(y_true, y_pred)
    if num_classes >= 5:
        top5_preds = np.argpartition(y_prob, -5, axis=1)[:, -5:]
        results["top5_accuracy"] = np.mean(np.any(top5_preds == np.asarray(y_true).reshape(-1, 1), axis=1))
    if num_classes >= 10:
        top10_preds = np.argpartition(y_prob, -10, axis=1)[:, -10:]
        results["top10_accuracy"] = np.mean(np.any(top10_preds == np.asarray(y_true).reshape(-1, 1), axis=1))
    results["bal_acc"] = float(balanced_accuracy_score(y_true, y_pred))
    results["f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    results["auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    return results, model

