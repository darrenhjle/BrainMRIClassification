# src/train_resnet_finetune.py
# resnet34 fine-tuning script with dropout and early stopping

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ─── 1) DATA LOADERS ─────────────────────────────────────────────────────────────
def get_loader(data_dir, batch_size, shuffle=True, is_train=True):
    """
    Returns a DataLoader over data_dir/{train,test}.
    Uses augmentations for training.
    """

    mean = [0.23266233503818512, 0.23266147077083588, 0.23267123103141785]
    std  = [0.20309168100357056, 0.2030913084745407, 0.2031048685312271]

    if is_train:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    ds = datasets.ImageFolder(str(data_dir), transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle), ds


# ─── 2) TRAIN & EVAL ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)
        loss  = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (preds.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss/total, correct/total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs)
            loss  = criterion(preds, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += (preds.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss/total, correct/total


# ─── 3) MAIN ─────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # — DataLoaders —
    train_loader, train_ds = get_loader(Path(args.proc_dir)/"train",
                                        args.batch_size,
                                        shuffle=True, is_train=True)
    val_loader,   _   = get_loader(Path(args.proc_dir)/"test",
                                 args.batch_size,
                                 shuffle=False, is_train=False)

    # — Model & Fine‐tuning setup —
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    num_feats = model.fc.in_features

    # ADDED: dropout before final FC
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),                # <-- drop half the features during training
        nn.Linear(num_feats, len(train_ds.classes))
    )

    model = model.to(device)

    # Freeze all layers, then unfreeze layer3, layer4 and fc
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc"):
            param.requires_grad = True

    # — Optimizer & Loss —
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4  # L2 regularization
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',             # because we want to minimize val loss
        factor=args.lr_factor,  # use argument for factor
        patience=args.lr_patience, # use argument for patience
    )


    # — Early‐stopping setup (patience=5) —
    best_val_loss = float('inf')
    patience, patience_limit = 0, 5

    # — Metrics storage —
    train_losses, train_accs = [], []
    val_losses,   val_accs   = [], []

    # — Training loop —
    for epoch in range(1, args.epochs+1):
        tloss, tacc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vloss, vacc = evaluate(model, val_loader,   criterion, device)
        
        # Save current LR before stepping
        prev_lr = optimizer.param_groups[0]['lr']
        scheduler.step(vloss)
        curr_lr = optimizer.param_groups[0]['lr']

        # Log if learning rate changed
        if curr_lr != prev_lr:
            print(f"[INFO] LR reduced: {prev_lr:.6f} → {curr_lr:.6f}")


        train_losses.append(tloss); train_accs.append(tacc)
        val_losses.append(vloss);     val_accs.append(vacc)

        print(f"Epoch {epoch:02d} | "
              f"Train: loss={tloss:.4f}, acc={tacc:.3f} | "
              f" Val:  loss={vloss:.4f}, acc={vacc:.3f}")

        # ADDED: early‐stopping check
        if vloss < best_val_loss:
            best_val_loss = vloss
            patience = 0
            # save best model
            best_ckpt = Path(args.output_dir)/"best_resnet34.pth"
            best_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"No improvement for {patience_limit} epochs — early stopping.")
                break

        # Save this epoch's checkpoint (optional)
        ckpt = Path(args.output_dir)/f"resnet34_ft_epoch{epoch:02d}.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)

    # — Plot training curves —
    epochs = range(1, len(train_losses)+1)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses,   label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss Curve")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs,   label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Acc"); plt.title("Accuracy Curve")
    plt.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir",    type=str,   default="data/processed",
                   help="Processed data folder")
    p.add_argument("--output_dir",  type=str,   default="checkpoints",
                   help="Where to save checkpoints")
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--epochs",      type=int,   default=10)
    p.add_argument("--lr",          type=float, default=1e-4,
                   help="Learning rate for fine-tuning")
    p.add_argument("--lr_factor",   type=float, default=0.5,
                   help="Factor by which to reduce learning rate")
    p.add_argument("--lr_patience", type=int,   default=3,
                   help="Number of epochs with no improvement after which LR will be reduced")
    args = p.parse_args()
    main(args)

# to run this script, use the command:
# python src/train_resnet_finetune.py --proc_dir data/processed --output_dir checkpoints/resnet34 --batch_size 16 --epochs 20 --lr 1e-3 --lr_factor 0.5 --lr_patience 3

