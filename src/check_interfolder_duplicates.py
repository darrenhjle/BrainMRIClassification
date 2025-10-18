# src/check_duplicates.py

import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def find_interfolder_duplicates(trainFolder: Path, testFolder: Path, ext: str = "jpg"):
    """
    Scan two folders for exact duplicate images by file hash.
    Returns:
      dupes: list of (folder1_path, folder2_path) pairs
      all_files1: list of all image paths found in folder1
      all_files2: list of all image paths found in folder2
    """
    seen = {}
    dupes = []
    trainFiles = list(trainFolder.rglob(f"*.{ext}"))
    testFiles = list(testFolder.rglob(f"*.{ext}"))

    for img_path in trainFiles + testFiles:
        data = img_path.read_bytes()
        h = hashlib.md5(data).hexdigest()
        if h in seen:
            # If we have seen this hash before, it's a duplicate
            origPath = seen[h]
            dupePath = img_path
            dupes.append((origPath, dupePath))
        else:
            # Otherwise, store the hash with the image path
            seen[h] = img_path

    all_files = trainFiles + testFiles
    return dupes, all_files


def remove_interfolder_duplicates(testFolder: Path, dupes, ext="jpg"):
    """
    Move duplicate test files into a duplicates_backup/<class>/ folder.
    """
    backup_folder = testFolder / "duplicates_backup"
    # put all backups in data/duplicates/<class>
    backup_folder = testFolder.parent.parent / "duplicates"

    backup_folder.mkdir(parents=True, exist_ok=True)

    for orig, dup in dupes:
        cls = dup.parent.name
        backup_cls_folder = backup_folder / cls
        backup_cls_folder.mkdir(exist_ok=True)
        shutil.move(str(dup), str(backup_cls_folder / dup.name))
    
    print(f"Moved {len(dupes)} duplicates to {backup_cls_folder / dup.name}")


def print_summary(all_files, dupes):
    total_per_class = Counter(p.parent.name for p in all_files)
    dup_per_class   = Counter(dup.parent.name for _, dup in dupes)
    unique_per_class = {
        cls: total_per_class[cls] - dup_per_class.get(cls, 0)
        for cls in total_per_class
    }

    print("\n====== DUPLICATE SUMMARY ======")
    print("Class       | Before | Duplicates | After ")
    print("------------|--------|------------|-------")
    for cls in sorted(total_per_class):
        print(f"{cls:<12} | "
              f"{total_per_class[cls]:6} | "
              f"{dup_per_class.get(cls,0):10} | "
              f"{unique_per_class[cls]:6}")
    total_before = sum(total_per_class.values())
    total_dups   = len(dupes)
    total_after  = total_before - total_dups
    print("------------|--------|------------|-------")
    print(f"{'TOTAL':<12} | "
          f"{total_before:6} | "
          f"{total_dups:10} | "
          f"{total_after:6}")
    print("================================\n")


class DuplicateViewer:
    def __init__(self, dupes):
        self.dupes = dupes
        self.idx = 0
        self.fig, self.axes = plt.subplots(1, 2, figsize=(10, 5))
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.show_pair()

    def show_pair(self):
        orig, dup = self.dupes[self.idx]
        im1 = Image.open(orig); im2 = Image.open(dup)
        c1, c2 = orig.parent.name, dup.parent.name

        self.axes[0].clear()
        self.axes[0].imshow(im1)
        self.axes[0].set_title(f"{c1} (Original)\n{orig.name}", fontsize=10)
        self.axes[0].axis("off")

        self.axes[1].clear()
        self.axes[1].imshow(im2)
        self.axes[1].set_title(f"{c2} (Duplicate)\n{dup.name}", fontsize=10)
        self.axes[1].axis("off")

        self.fig.suptitle(
            f"Pair {self.idx+1}/{len(self.dupes)}  —  ←/→ navigate, 'q'/ESC to quit",
            fontsize=12
        )
        plt.tight_layout()
        plt.draw()

    def on_key(self, event):
        if event.key == 'right':
            self.idx = (self.idx + 1) % len(self.dupes); self.show_pair()
        elif event.key == 'left':
            self.idx = (self.idx - 1) % len(self.dupes); self.show_pair()
        elif event.key in ('q', 'escape'):
            plt.close(self.fig)


def main():
    parser = argparse.ArgumentParser(description="Check and optionally remove duplicate images")
    parser.add_argument("--train",  required=True, help="Train Directory to scan")
    parser.add_argument("--test",   required=True, help="Test Directory to scan")
    parser.add_argument("--ext",    default="jpg", help="Image extension (jpg/png)")
    parser.add_argument("--remove", action="store_true",
                        help="Move duplicates into a backup folder")
    args = parser.parse_args()

    trainFolder = Path(args.train)
    testFolder = Path(args.test)
    dupes, all_files = find_interfolder_duplicates(trainFolder, testFolder, args.ext)
    print_summary(all_files, dupes)

    if not dupes:
        print("No exact duplicates found.")
        return
    else:
        print(f"Found {len(dupes)} duplicate pair(s).")
        if args.remove:
            remove_interfolder_duplicates(testFolder, dupes, args.ext)
        else:
            print("Launching viewer—use --remove to move duplicates instead.")
            viewer = DuplicateViewer(dupes)
            plt.show()


if __name__ == "__main__":
    main()

# to run this script, use the command:
# python src/check_interfolder_duplicates.py --train data/raw/train --test data/raw/test --ext jpg
# or to remove duplicates:
# python src/check_interfolder_duplicates.py --train data/raw/train --test data/raw/test --ext jpg --remove