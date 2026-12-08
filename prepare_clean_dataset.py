
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, shutil, os, re

from PIL import Image

PROJECT = Path(r"C:\Users\ishas\Desktop\poultry_health_system")
SOURCE = PROJECT / "data" 
OUTPUT = PROJECT / "data" / "clean_dataset"

CLASSES = ["Healthy", "Bumblefoot", "Coryza", "CRD", "Fowlpox"]

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_stem(stem):
    # Remove common Roboflow augmentation/version suffixes while preserving
    # the core source-like identifier.
    s = stem.lower()
    s = re.sub(r'[_-](flip|horizontal|vertical|rot\d+|rotate\d+|brightness.*|exposure.*)$', '', s)
    s = re.sub(r'[_-]\d+$', '', s)
    return s

def collect_images():
    records = []
    for split in ["train", "valid", "test"]:
        split_dir = SOURCE / split
        if not split_dir.exists():
            continue
        for cls in CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for p in cls_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    records.append((split, cls, p))
    return records

def main():
    if not SOURCE.exists():
        raise SystemExit(f"Dataset folder not found: {SOURCE}")

    records = collect_images()
    if not records:
        raise SystemExit("No images found. Check the dataset folder structure.")

    # Exact duplicate detection.
    hash_to_files = defaultdict(list)
    for split, cls, p in records:
        try:
            hash_to_files[file_hash(p)].append((split, cls, p))
        except Exception as e:
            print("Could not hash:", p, e)

    # Group exact duplicates together. For near-duplicate augmented images,
    # group by normalized filename stem when that identifier appears multiple times.
    groups = {}
    for split, cls, p in records:
        h = file_hash(p)
        stem_key = normalize_stem(p.stem)
        # Prefer exact hash group; otherwise use class + normalized stem.
        key = ("hash", h)
        groups.setdefault(key, []).append((split, cls, p))

    # Merge same-class files with the same normalized stem into a group.
    stem_groups = defaultdict(list)
    for split, cls, p in records:
        stem_groups[(cls, normalize_stem(p.stem))].append((split, cls, p))

    merged = []
    used = set()
    for key, items in stem_groups.items():
        if len(items) > 1:
            ids = tuple(str(x[2].resolve()) for x in items)
            for x in items:
                used.add(str(x[2].resolve()))
            merged.append(items)

    # Any files not captured by a multi-file stem group become singleton groups.
    for split, cls, p in records:
        if str(p.resolve()) not in used:
            merged.append([(split, cls, p)])

    # Deterministic shuffle-free assignment by sorted groups.
    # Target approximately 70/15/15 while keeping each group intact.
    import random
    rng = random.Random(42)
    rng.shuffle(merged)

    # Stratify by class at group level.
    by_class = defaultdict(list)
    for group in merged:
        cls = group[0][1]
        by_class[cls].append(group)

    assignments = {}
    for cls, class_groups in by_class.items():
        n = len(class_groups)
        n_train = round(n * 0.70)
        n_valid = round(n * 0.15)
        # Ensure at least one validation/test group when possible.
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_valid = max(1, min(n - n_train - 1, n_valid))
        n_test = n - n_train - n_valid

        for g in class_groups[:n_train]:
            assignments[id(g)] = "train"
        for g in class_groups[n_train:n_train+n_valid]:
            assignments[id(g)] = "valid"
        for g in class_groups[n_train+n_valid:]:
            assignments[id(g)] = "test"

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    counts = Counter()
    group_counts = Counter()

    for group in merged:
        dest_split = assignments[id(group)]
        cls = group[0][1]
        group_counts[(dest_split, cls)] += 1
        for _, _, src in group:
            dest_dir = OUTPUT / dest_split / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            # Prefix with hash to avoid filename collisions.
            new_name = f"{file_hash(src)[:12]}_{src.name}"
            shutil.copy2(src, dest_dir / new_name)
            counts[(dest_split, cls)] += 1

    print("\nCLEAN DATASET CREATED")
    print("Output:", OUTPUT)
    print("\nImage counts:")
    for split in ["train", "valid", "test"]:
        print(f"\n{split.upper()}")
        for cls in CLASSES:
            print(f"  {cls:12s}: {counts[(split, cls)]}")

    print("\nGroup counts:")
    for split in ["train", "valid", "test"]:
        print(f"\n{split.upper()}")
        for cls in CLASSES:
            print(f"  {cls:12s}: {group_counts[(split, cls)]}")

    print("\nExcluded class: Unlabeled")
    print("\nIMPORTANT: This script is conservative. It keeps groups together,")
    print("but filename-based grouping cannot guarantee detection of every")
    print("possible near-duplicate. We will verify the resulting split next.")

if __name__ == "__main__":
    main()
