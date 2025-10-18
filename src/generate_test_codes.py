# src/generate_test_codes.py

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# import your ConvAutoencoder definition
from train_autoencoder import ConvAutoencoder

def main(ae_ckpt: str, proc_dir: str, output: str, batch_size: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1) Load the trained autoencoder
    model = ConvAutoencoder()
    state = torch.load(ae_ckpt, map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    # 2) Build DataLoader for processed test set
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])
    test_ds = datasets.ImageFolder(
        Path(proc_dir) / "test",
        transform=tf
    )
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 3) Encode all test images
    all_codes, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            _, z  = model(imgs)
            all_codes.append(z.cpu())
            all_labels.extend(labels.tolist())

    codes = torch.cat(all_codes, dim=0)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"codes": codes, "labels": all_labels}, out_path)
    print(f"Saved {codes.shape[0]} test codes to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ae_ckpt", required=True,
        help="Path to your trained AE checkpoint (e.g. checkpoints/ae/ae_epoch20.pth)"
    )
    parser.add_argument(
        "--proc_dir", default="data/processed",
        help="Processed data directory containing train/ and test/"
    )
    parser.add_argument(
        "--output", default="checkpoints/ae/test_codes.pt",
        help="Where to save the encoded test codes"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size for encoding"
    )
    args = parser.parse_args()
    main(args.ae_ckpt, args.proc_dir, args.output, args.batch_size)

# to run this script:
# python src/generate_test_codes.py --ae_ckpt checkpoints/ae/ae_epoch20.pth --proc_dir data/processed --output checkpoints/ae/test_codes.pt --batch_size 32