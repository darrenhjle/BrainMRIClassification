#!/usr/bin/env python3
# src/preprocess_and_dedupe.py

import argparse
import hashlib
import shutil
from pathlib import Path
from collections import Counter

def find_interfolder_duplicates(train_dir: Path, test_dir: Path, ext="jpg"):
    """Scan train+test for exact duplicates by MD5 hash."""
    seen = {}
    dupes = []
    all_paths = list(train_dir.rglob(f"*.{ext}")) + list(test_dir.rglob(f"*.{ext}"))
    for p in all_paths:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            # first-seen: seen[h], duplicate: p
            dupes.append((seen[h], p))
        else:
            seen[h] = p
    return dupes

def backup_duplicates(dupes, raw_root: Path):
    """Move duplicates into data/duplicates/<class>/..."""
    dup_root = raw_root.parent / "duplicates"
    for _, dup_path in dupes:
        cls = dup_path.parent.name
        dst = dup_root / cls
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(dup_path), str(dst / dup_path.name))
    print(f"→ Copied {len(dupes)} duplicates into {dup_root}")

def copy_unique(raw_root: Path, proc_root: Path, dupes):
    """Copy everything except the backed-up duplicates into data/processed."""
    numOfUnique = 0
    dup_set = {p2 for _, p2 in dupes}
    for split in ("train", "test"):
        for cls_dir in (raw_root / split).iterdir():
            if not cls_dir.is_dir(): 
                continue
            for img in cls_dir.iterdir():
                if img in dup_set:
                    continue
                rel = img.relative_to(raw_root / split)
                out = proc_root / split / rel.parent.name / rel.name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(img), str(out))
                numOfUnique += 1
    print(f"→ Copied {numOfUnique} unique files to {proc_root}")            

def print_summary(raw_root: Path, dupes):
    all_paths = list((raw_root / "train").rglob("*.*")) + list((raw_root / "test").rglob("*.*"))
    total = Counter(p.parent.name for p in all_paths)
    dupc  = Counter(p2.parent.name for _, p2 in dupes)
    print("\n===== DUPLICATE SUMMARY =====")
    for cls in sorted(total):
        print(f"{cls: <12}: {total[cls]} files, {dupc.get(cls,0)} dupes")
    print("=============================\n")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw",  type=Path, help="data/raw directory (with train/test)")
    p.add_argument("--proc", type=Path, help="data/processed directory")
    p.add_argument("--ext",  default="jpg", help="image extension to scan")
    args = p.parse_args()

    train_dir = args.raw / "train"
    test_dir  = args.raw / "test"

    # 1) find duplicates
    dupes = find_interfolder_duplicates(train_dir, test_dir, args.ext)
    print_summary(args.raw, dupes)

    if dupes:
        # 2) backup duplicates
        backup_duplicates(dupes, args.raw)
    else:
        print("→ No inter-folder duplicates detected.")

    # 3) copy unique files into processed/
    copy_unique(args.raw, args.proc, dupes)

if __name__ == "__main__":
    main()

# to run this script, use:
# python src/preprocess_and_dedupe.py --raw data/raw --proc data/processed --ext jpg