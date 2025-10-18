# src/train_mobilenet.py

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
    Returns a DataLoader over data_dir/train or data_dir/test.
    Uses stronger augmentations for training.
    """
    if is_train:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
        ])
    else:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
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
    val_loader,   val_ds   = get_loader(Path(args.proc_dir)/"test",
                                        args.batch_size,
                                        shuffle=False, is_train=False)

    # — Model setup with MobileNetV2 (transfer learning) —
    model = models.mobilenet_v2(pretrained=True)
    # 1) Freeze all backbone parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2) Unfreeze the last four feature blocks for fine-tuning
    #    MobilenetV2.features is a Sequential of length 19
    for idx in range(-4, 0):
        for param in model.features[idx].parameters():
            param.requires_grad = True

    # 3) Replace classifier head with Dropout + Linear
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_feats, len(train_ds.classes))
    )
    model = model.to(device)

    # — Loss, optimizer (with weight decay) —
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )

    # — Scheduler (ReduceLROnPlateau) —
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.lr_factor,
        patience=args.lr_patience,
    )

    # — Early-stopping setup (patience=3) —
    best_val_loss  = float('inf')
    patience       = 0
    patience_limit = 3

    # — Metrics storage —
    train_losses, train_accs = [], []
    val_losses,   val_accs   = [], []

    # — Training loop —
    for epoch in range(1, args.epochs+1):
        tloss, tacc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vloss, vacc = evaluate(model, val_loader,   criterion, device)

        # step scheduler with validation loss
        scheduler.step(vloss)

        train_losses.append(tloss); train_accs.append(tacc)
        val_losses.append(vloss);   val_accs.append(vacc)

        print(f"Epoch {epoch:02d} | "
              f"Train: loss={tloss:.4f}, acc={tacc:.3f} | "
              f" Val:  loss={vloss:.4f}, acc={vacc:.3f}")

        # Early stopping
        if vloss < best_val_loss:
            best_val_loss = vloss
            patience      = 0
            best_ckpt     = Path(args.output_dir)/"best_mobilenet_v2.pth"
            best_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"No improvement for {patience_limit} epochs — stopping early.")
                break

        # Save checkpoint per epoch
        ckpt = Path(args.output_dir)/f"mobilenet_v2_epoch{epoch:02d}.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)

    # — Plot training curves —
    epochs = range(1, len(train_losses)+1)
    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses,   label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Loss Curve")

    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs,   label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Acc"); plt.legend(); plt.title("Accuracy Curve")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc_dir",    type=str,   default="data/processed",
                        help="Processed data folder")
    parser.add_argument("--output_dir",  type=str,   default="checkpoints/mobilenet_v2",
                        help="Where to save checkpoints")
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--epochs",      type=int,   default=20,
                        help="Max number of epochs")
    parser.add_argument("--lr",          type=float, default=1e-4,
                        help="Learning rate for classifier head and unfrozen blocks")
    parser.add_argument("--lr_factor",   type=float, default=0.5,
                        help="Factor by which to reduce LR on plateau")
    parser.add_argument("--lr_patience", type=int,   default=3,
                        help="Epochs with no val-loss improvement before reducing LR")
    args = parser.parse_args()
    main(args)

# to run:
#  python src/train_mobilenet.py --proc_dir data/processed --output_dir checkpoints/mobilenet_v2 --batch_size 32 --epochs 20 --lr 1e-4 --lr_factor 0.5 --lr_patience 3