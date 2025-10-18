# src/train_cnn.py

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ─── 1) MODEL DEFINITION ─────────────────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(0.5),               # added dropout for regularization
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# ─── 2) DATA LOADER ───────────────────────────────────────────────────────────────
def get_loader(data_dir, batch_size, shuffle=True):
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    ds = datasets.ImageFolder(str(data_dir), transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ─── 3) TRAIN & EVAL FUNCTIONS ───────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, num = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)
        loss = criterion(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        _, predicted = preds.max(1)
        correct += (predicted == labels).sum().item()
        num += imgs.size(0)

    return total_loss/num, correct/num

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, num = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs)
            loss = criterion(preds, labels)

            total_loss += loss.item() * imgs.size(0)
            _, predicted = preds.max(1)
            correct += (predicted == labels).sum().item()
            num += imgs.size(0)

    return total_loss/num, correct/num

# ─── 4) MAIN ─────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # prepare data loaders
    train_loader = get_loader(Path(args.proc_dir)/"train", args.batch_size, shuffle=True)
    val_loader   = get_loader(Path(args.proc_dir)/"test",  args.batch_size, shuffle=False)

    # instantiate model, loss, optimizer, scheduler
    model     = SimpleCNN(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # lists for tracking metrics
    train_losses, train_accs = [], []
    val_losses,   val_accs   = [], []

    # training loop
    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, val_loader,   criterion, device)
        scheduler.step()

        # record metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # log to console
        print(f"Epoch {epoch:02d} | "
              f"Train: loss={train_loss:.4f}, acc={train_acc:.3f} | "
              f"Val:   loss={val_loss:.4f}, acc={val_acc:.3f}")

        # save a checkpoint each epoch
        chkpt = Path(args.output_dir) / f"cnn_epoch{epoch:02d}.pth"
        chkpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), chkpt)

    # ─── 5) PLOT METRICS ────────────────────────────────────────────────────────────
    epochs = range(1, args.epochs+1)
    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses,   label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs,   label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir",   type=str, default="data/processed",
                   help="Base processed data dir containing train/ & test/")
    p.add_argument("--output_dir", type=str, default="checkpoints",
                   help="Where to save model checkpoints")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs",     type=int, default=10)
    p.add_argument("--lr",         type=float, default=1e-3)
    args = p.parse_args()
    main(args)

# to run this script:
# python src/train_cnn.py --proc_dir data/processed --output_dir checkpoints/cnn --batch_size 32 --epochs 20 --lr 1e-3