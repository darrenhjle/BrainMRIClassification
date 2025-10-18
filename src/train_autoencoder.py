# src/train_autoencoder.py

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim

# ─── 1) MODEL ───────────────────────────────────────────────────────────────────
class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # 224→112
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), # 112→56
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64*56*56, latent_dim)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64*56*56),
            nn.ReLU(),
            nn.Unflatten(1, (64,56,56)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), # 56→112
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),  # 112→224
            nn.Sigmoid()  # output in [0,1]
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


# ─── 2) TRAIN LOOP ───────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for imgs, _ in loader:
        imgs = imgs.to(device)
        recon, _ = model(imgs)
        loss = criterion(recon, imgs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


# ─── 3) MAIN ─────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # DataLoader
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])
    ds = datasets.ImageFolder(str(Path(args.proc_dir)/"train"), transform=tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4)

    # Model, loss, optimizer
    model = ConvAutoencoder(latent_dim=args.latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Train
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, loader, criterion, optimizer, device)
        print(f"Epoch {epoch}/{args.epochs}  Reconstruction MSE: {loss:.4f}")
        # save checkpoint
        ckpt = Path(args.output_dir)/f"ae_epoch{epoch:02d}.pth"
        ckpt.parent.mkdir(exist_ok=True, parents=True)
        torch.save(model.state_dict(), ckpt)

    # After training, dump all latent codes + labels
    model.eval()
    codes, labels = [], []
    with torch.no_grad():
        for imgs, lbs in loader:
            imgs = imgs.to(device)
            _, z = model(imgs)
            codes.append(z.cpu())
            labels.extend(lbs.tolist())
    codes = torch.cat(codes, dim=0)
    torch.save({"codes": codes, "labels": labels},
               Path(args.output_dir)/"latent_codes.pt")
    print("Saved latent codes and labels.")

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir",   type=str,   default="data/processed",
                   help="Processed data dir with train/ & test/")
    p.add_argument("--output_dir", type=str,   default="checkpoints/ae",
                   help="Where to save AE checkpoints & latent codes")
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--latent_dim", type=int,   default=128)
    args = p.parse_args()
    main(args)

# to run this script, use the command:
# python src/train_autoencoder.py --proc_dir data/processed --output_dir checkpoints/ae --batch_size 32 --epochs 20 --lr 1e-3 --latent_dim 128