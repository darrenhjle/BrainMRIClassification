# src/train_densenet121.py

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt


# ─── 1) DATA LOADERS ─────────────────────────────────────────────────────────────
def get_loader(data_dir, batch_size, shuffle=True, is_train=True):
    """
    Returns a DataLoader over data_dir/train or data_dir/test.
    Uses augmentations for training.
    """
    if is_train:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            # transforms.Normalize([0.485,0.456,0.406],
            #                      [0.229,0.224,0.225])
            transforms.Normalize([0.23266233503818512, 0.23266147077083588, 0.23267123103141785],
                            [0.20309168100357056, 0.2030913084745407, 0.2031048685312271])

        ])
    else:
        tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.23266233503818512, 0.23266147077083588, 0.23267123103141785],
                            [0.20309168100357056, 0.2030913084745407, 0.2031048685312271])

            # transforms.Normalize([0.485,0.456,0.406],
            #                      [0.229,0.224,0.225])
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
                                        shuffle=True,  is_train=True)
    val_loader,   val_ds   = get_loader(Path(args.proc_dir)/"test",
                                        args.batch_size,
                                        shuffle=False, is_train=False)

    # — Model setup with DenseNet-121 (transfer learning) —
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    # 1) Freeze all pretrained layers
    for param in model.parameters():
        param.requires_grad = False

    # 2) Unfreeze the last DenseBlock + final norm
    #    model.features is a Sequential of 12 modules; indices 10=denseblock4, 11=norm5
    for idx in (8, 9, 10, 11):
        for param in model.features[idx].parameters():
            param.requires_grad = True

    # 3) Replace classifier head with Dropout + Linear
    num_feats = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_feats, len(train_ds.classes))
    )
    model = model.to(device)

    # — Loss, optimizer (with weight decay), scheduler —
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=args.factor,
        patience=args.patience,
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
        scheduler.step(vloss)  # Adjust learning rate based on validation loss

        train_losses.append(tloss); train_accs.append(tacc)
        val_losses.append(vloss);     val_accs.append(vacc)

        print(f"Epoch {epoch:02d} | Train: loss={tloss:.4f}, acc={tacc:.3f} | "
              f" Val: loss={vloss:.4f}, acc={vacc:.3f}")

        # — Early stopping check —
        if vloss < best_val_loss:
            best_val_loss = vloss
            patience      = 0
            best_ckpt     = Path(args.output_dir)/"best_densenet121.pth"
            best_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"No improvement for {patience_limit} epochs — early stopping.")
                break

        # Save checkpoint per epoch (optional)
        ckpt = Path(args.output_dir)/f"densenet121_epoch{epoch:02d}.pth"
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
    parser.add_argument("--output_dir",  type=str,   default="checkpoints/densenet121",
                        help="Where to save checkpoints")
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--epochs",      type=int,   default=20,
                        help="Max number of epochs")
    parser.add_argument("--lr",          type=float, default=1e-4,
                        help="Learning rate for classifier head and unfrozen blocks")
    parser.add_argument("--patience",    type=int,   default=3,
                        help="Number of epochs with no improvement after which learning rate will be reduced")
    parser.add_argument("--factor", type=float, default=0.5, 
                        help="Factor by which the learning rate will be reduced")
    args = parser.parse_args()
    main(args)

# to run this script:
# python src/train_densenet121.py --proc_dir data/processed --output_dir checkpoints/densenet121 --batch_size 32 --epochs 20 --lr 1e-4 --patience 3 --factor 0.5
# Note: This script uses DenseNet-121 for transfer learning on a dataset structured in ImageFolder format.
