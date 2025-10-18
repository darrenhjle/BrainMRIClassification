# src/check_duplicates.py

import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

def find_duplicates(folder: Path, ext: str = "jpg"):
    """
    Scan the given folder (recursively) for exact duplicate images by file hash.
    Returns:
      dupes: list of (original_path, duplicate_path) pairs
      all_files: list of all image paths found
    """
    seen = {}
    dupes = []
    all_files = list(folder.rglob(f"*.{ext}"))
    for img_path in all_files:
        data = img_path.read_bytes()
        h = hashlib.md5(data).hexdigest()
        if h in seen:
            dupes.append((seen[h], img_path))
        else:
            seen[h] = img_path
    return dupes, all_files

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

def remove_duplicates(folder: Path, dupes, ext="jpg"):
    """
    Move duplicate files into a duplicates_backup/<class>/ folder.
    """
    for orig, dup in dupes:
        cls = dup.parent.name
        backup_dir = folder / "duplicates_backup" / cls
        backup_dir.mkdir(parents=True, exist_ok=True)
        target = backup_dir / dup.name
        shutil.move(str(dup), str(target))
        print(f"Moved duplicate {dup} → {target}")
    print(f"\nRemoved {len(dupes)} duplicates; originals kept in place.")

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
    parser.add_argument("--dir",    required=True, help="Directory to scan")
    parser.add_argument("--ext",    default="jpg",  help="Image extension (jpg/png)")
    parser.add_argument("--remove", action="store_true",
                        help="Move duplicates into a backup folder")
    args = parser.parse_args()

    folder = Path(args.dir)
    dupes, all_files = find_duplicates(folder, args.ext)
    print_summary(all_files, dupes)

    if not dupes:
        print("No exact duplicates found.")
        return

    print(f"Found {len(dupes)} duplicate pair(s).")
    if args.remove:
        remove_duplicates(folder, dupes, args.ext)
    else:
        print("Launching viewer—use --remove to move duplicates instead.")
        viewer = DuplicateViewer(dupes)
        plt.show()

if __name__ == "__main__":
    main()

# to run this script, use the command:
# python src/check_intrafolder_duplicates.py --dir data/raw/train --ext jpg
# or to remove duplicates:
# python src/check_intrafolder_duplicates.py --dir data/raw/train --ext jpg --remove