# src/train_efficientnet_b0.py

# import argparse
# from pathlib import Path

# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# from torchvision import datasets, transforms, models
# import matplotlib.pyplot as plt


# # ─── 1) DATA LOADERS ─────────────────────────────────────────────────────────────
# def get_loader(data_dir, batch_size, shuffle=True, is_train=True):
#     """
#     Returns a DataLoader over data_dir/train or data_dir/test.
#     Uses stronger augmentations for training.
#     """
#     if is_train:
#         tf = transforms.Compose([
#             transforms.Resize((224,224)),
#             transforms.RandomHorizontalFlip(0.3),
#             transforms.RandomRotation(10),
#             transforms.ToTensor(),
#             transforms.Normalize([0.485,0.456,0.406],
#                                  [0.229,0.224,0.225])
#         ])
#     else:
#         tf = transforms.Compose([
#             transforms.Resize((224,224)),
#             transforms.ToTensor(),
#             transforms.Normalize([0.485,0.456,0.406],
#                                  [0.229,0.224,0.225])
#         ])
#     ds = datasets.ImageFolder(str(data_dir), transform=tf)
#     return DataLoader(ds, batch_size=batch_size, shuffle=shuffle), ds


# # ─── 2) TRAIN & EVAL ─────────────────────────────────────────────────────────────
# def train_one_epoch(model, loader, criterion, optimizer, device):
#     model.train()
#     total_loss, correct, total = 0.0, 0, 0
#     for imgs, labels in loader:
#         imgs, labels = imgs.to(device), labels.to(device)
#         preds = model(imgs)
#         loss  = criterion(preds, labels)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item() * imgs.size(0)
#         correct    += (preds.argmax(1) == labels).sum().item()
#         total      += imgs.size(0)

#     return total_loss/total, correct/total


# def evaluate(model, loader, criterion, device):
#     model.eval()
#     total_loss, correct, total = 0.0, 0, 0
#     with torch.no_grad():
#         for imgs, labels in loader:
#             imgs, labels = imgs.to(device), labels.to(device)
#             preds = model(imgs)
#             loss  = criterion(preds, labels)
#             total_loss += loss.item() * imgs.size(0)
#             correct    += (preds.argmax(1) == labels).sum().item()
#             total      += imgs.size(0)
#     return total_loss/total, correct/total


# # ─── 3) MAIN ─────────────────────────────────────────────────────────────────────
# def main(args):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("Using device:", device)

#     # — DataLoaders —
#     train_loader, train_ds = get_loader(Path(args.proc_dir)/"train",
#                                         args.batch_size,
#                                         shuffle=True,  is_train=True)
#     val_loader,   val_ds   = get_loader(Path(args.proc_dir)/"test",
#                                         args.batch_size,
#                                         shuffle=False, is_train=False)

#     # — Model setup with EfficientNet-B0 —
#     model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
#     # Freeze early layers but unfreeze later feature layers for fine-tuning
#     # First freeze everything
#     for param in model.parameters():
#         param.requires_grad = False
    
#     # Unfreeze the last two blocks of EfficientNet features
#     # This allows fine-tuning of higher-level features while keeping earlier layers frozen
#     for i, layer in enumerate(model.features):
#         if i >= len(model.features) - 4:  # Unfreeze last 4 blocks
#             for param in layer.parameters():
#                 param.requires_grad = True

#     # Replace classifier head with Dropout + Linear
#     num_feats = model.classifier[1].in_features
#     model.classifier = nn.Sequential(
#         nn.Dropout(p=0.5),                     # added dropout
#         nn.Linear(num_feats, len(train_ds.classes))
#     )
#     model = model.to(device)

#     # — Loss, optimizer (with weight decay), scheduler —
#     criterion = nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(
#         filter(lambda p: p.requires_grad, model.parameters()),
#         lr=args.lr,
#         weight_decay=1e-4                      # L2 regularization
#     )
#     # Learning rate scheduler with parameters from args
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode='min',
#         factor=args.lr_factor,
#         patience=args.lr_patience
#     )

#     # — Early-stopping setup (patience=3) —
#     best_val_loss    = float('inf')
#     patience         = 0
#     patience_limit   = 3

#     # — Metrics storage —
#     train_losses, train_accs = [], []
#     val_losses,   val_accs   = [], []

#     # — Training loop —
#     for epoch in range(1, args.epochs+1):
#         tloss, tacc = train_one_epoch(model, train_loader, criterion, optimizer, device)
#         vloss, vacc = evaluate(model, val_loader,   criterion, device)
        
#         # Update learning rate scheduler based on validation loss
#         scheduler.step(vloss)

#         train_losses.append(tloss)
#         train_accs.append(tacc)
#         val_losses.append(vloss)
#         val_accs.append(vacc)

#         print(f"Epoch {epoch:02d} | "
#               f"Train: loss={tloss:.4f}, acc={tacc:.3f} | "
#               f" Val:  loss={vloss:.4f}, acc={vacc:.3f}")

#         # — Early stopping check —
#         if vloss < best_val_loss:
#             best_val_loss = vloss
#             patience      = 0
#             # save best model
#             best_ckpt = Path(args.output_dir)/"best_efficientnet_b0.pth"
#             best_ckpt.parent.mkdir(parents=True, exist_ok=True)
#             torch.save(model.state_dict(), best_ckpt)
#         else:
#             patience += 1
#             if patience >= patience_limit:
#                 print(f"No improvement for {patience_limit} epochs — early stopping.")
#                 break

#         # Save this epoch's checkpoint (optional)
#         ckpt = Path(args.output_dir)/f"efficientnet_b0_epoch{epoch:02d}.pth"
#         ckpt.parent.mkdir(parents=True, exist_ok=True)
#         torch.save(model.state_dict(), ckpt)

#     # — Plot training curves —
#     epochs = range(1, len(train_losses)+1)
#     plt.figure(figsize=(10,4))

#     plt.subplot(1,2,1)
#     plt.plot(epochs, train_losses, label="Train Loss")
#     plt.plot(epochs, val_losses,   label="Val Loss")
#     plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Loss Curve")

#     plt.subplot(1,2,2)
#     plt.plot(epochs, train_accs, label="Train Acc")
#     plt.plot(epochs, val_accs,   label="Val Acc")
#     plt.xlabel("Epoch"); plt.ylabel("Acc"); plt.legend(); plt.title("Accuracy Curve")

#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--proc_dir",    type=str,   default="data/processed",
#                    help="Processed data folder")
#     p.add_argument("--output_dir",  type=str,   default="checkpoints/efficientnet_b0",
#                    help="Where to save checkpoints")
#     p.add_argument("--batch_size",  type=int,   default=32)
#     p.add_argument("--epochs",      type=int,   default=20,
#                    help="Max number of epochs")
#     p.add_argument("--lr",          type=float, default=1e-4,
#                    help="Learning rate for classifier head")
#     p.add_argument("--lr_patience", type=int, default=3,
#                    help="Number of epochs with no improvement after which learning rate will be reduced")
#     p.add_argument("--lr_factor",   type=float, default=0.5,
#                    help="Factor by which the learning rate will be reduced") 
#     args = p.parse_args()
#     main(args)

# to run this script:
# python src/train_efficientnet_b0.py --proc_dir data/processed --output_dir checkpoints/efficientnet_b0 --batch_size 32 --epochs 20 --lr 1e-4 --lr_patience 3 --lr_factor 0.5
# Note: Make sure you have the 'efficientnet_pytorch' package installed if using EfficientNet.

# Same code as train_efficientnet_b0.py, but with Grad-CAM visualization

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.io import read_image
from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
from PIL import Image

from torchsummary import summary


# ─── GradCAM Class ──────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.hook_handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.hook_handles.append(self.target_layer.register_backward_hook(backward_hook))

    def __call__(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        loss = output[0, class_idx]
        loss.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self):
        for handle in self.hook_handles:
            handle.remove()


# ─── Data Loader ────────────────────────────────────────────────────────────────
def get_loader(data_dir, batch_size, shuffle=True, is_train=True):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.3) if is_train else transforms.Lambda(lambda x: x),
        transforms.RandomRotation(10) if is_train else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize([0.23266233503818512, 0.23266147077083588, 0.23267123103141785],
                            [0.20309168100357056, 0.2030913084745407, 0.2031048685312271])
        # transforms.Normalize([0.485, 0.456, 0.406],
        #                      [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(str(data_dir), transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle), ds


# ─── Training/Evaluation ────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)
        loss = criterion(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (preds.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs)
            loss = criterion(preds, labels)
            total_loss += loss.item() * imgs.size(0)
            correct += (preds.argmax(1) == labels).sum().item()
            total += imgs.size(0)
    return total_loss / total, correct / total


# ─── Grad-CAM Visualization ─────────────────────────────────────────────────────
def visualize_gradcam(model, dataset, device):
    print("Generating Grad-CAM visualizations...")
    target_layer = model.features[-1]  # last conv block
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.23266233503818512, 0.23266147077083588, 0.23267123103141785],
                            [0.20309168100357056, 0.2030913084745407, 0.2031048685312271])
        # transforms.Normalize([0.485, 0.456, 0.406],
        #                      [0.229, 0.224, 0.225]),
    ])
    sample_indices = [0, 1]  # Change these to visualize more
    for idx in sample_indices:
        img_path, label = dataset.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img_tensor = val_tf(img).unsqueeze(0).to(device)

        gradcam = GradCAM(model, target_layer)
        cam = gradcam(img_tensor)
        gradcam.close()

        img_np = np.array(img.resize((224, 224)))
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(img_np)
        plt.title(f"Original (Label: {dataset.classes[label]})")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(img_np, alpha=0.6)
        plt.imshow(cam, cmap='jet', alpha=0.4)
        plt.title("Grad-CAM Heatmap")
        plt.axis("off")
        plt.show()


# ─── Main ───────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, train_ds = get_loader(Path(args.proc_dir) / "train",
                                        args.batch_size, shuffle=True, is_train=True)
    val_loader, val_ds = get_loader(Path(args.proc_dir) / "test",
                                    args.batch_size, shuffle=False, is_train=False)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    for param in model.parameters():
        param.requires_grad = False
    for i, layer in enumerate(model.features):
        if i >= len(model.features) - 4:
            for param in layer.parameters():
                param.requires_grad = True

    num_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_feats, len(train_ds.classes))
    )
    model = model.to(device)

    print("Model architecture:")
    summary(model, input_size=(3, 224, 224))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                           factor=args.lr_factor,
                                                           patience=args.lr_patience)

    best_val_loss = float('inf')
    patience = 0
    patience_limit = 3
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    for epoch in range(1, args.epochs + 1):
        tloss, tacc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vloss, vacc = evaluate(model, val_loader, criterion, device)
        scheduler.step(vloss)

        train_losses.append(tloss)
        train_accs.append(tacc)
        val_losses.append(vloss)
        val_accs.append(vacc)

        print(f"Epoch {epoch:02d} | Train loss={tloss:.4f}, acc={tacc:.3f} | Val loss={vloss:.4f}, acc={vacc:.3f}")

        if vloss < best_val_loss:
            best_val_loss = vloss
            patience = 0
            best_ckpt = Path(args.output_dir) / "efficientnet_b0_best.pth"
            best_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience += 1
            if patience >= patience_limit:
                print("Early stopping triggered.")
                break

        ckpt = Path(args.output_dir) / f"efficientnet_b0_epoch{epoch:02d}.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)

    # Plot training curves
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Acc"); plt.legend(); plt.title("Accuracy Curve")
    plt.tight_layout()
    plt.show()

    # ─── Grad-CAM Visualization ─────────────────────────────────────────────
    visualize_gradcam(model, val_ds, device)
    
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", type=str, default="data/processed",
                   help="Processed data folder")
    p.add_argument("--output_dir", type=str, default="checkpoints/efficientnet_b0",
                   help="Where to save checkpoints")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20,
                   help="Max number of epochs")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Learning rate for classifier head")
    p.add_argument("--lr_patience", type=int, default=3,
                   help="Number of epochs with no improvement after which learning rate will be reduced")
    p.add_argument("--lr_factor", type=float, default=0.5,
                   help="Factor by which the learning rate will be reduced")
    args = p.parse_args()
    main(args)
