"""
prepare_data.py — Step 1: get the photos ready for training.

What this file does:
1. Finds the datasets/ folder from the Kaggle download.
2. Copies the photos of the 5 classes we use into prepared/all/<weather>/.
3. Checks every photo and deletes broken ones.
4. Splits the photos into train / validation / test (70% / 15% / 15%).

How to run it (from cmd, inside the WEATHER folder):
    python code/prepare_data.py

Where do the photos come from?
Download the Kaggle dataset "DS Dataset":
    https://www.kaggle.com/datasets/vijayvkb98/ds-dataset
The easy way is from cmd (see docs/README.md):
    python code/download_data.py
It copies the dataset so the project folder looks like this:
    WEATHER/
        code/prepare_data.py
        DATA/
            datasets/
                Cloudy/     <- 312 photos
                Fog/        <- 300 photos
                Rainy/      <- 431 photos
                Sand/       <- 323 photos (we ignore this folder)
                Shine/      <- 259 photos
                Snow/       <- 204 photos
                Sunrise/    <- 376 photos (we ignore this folder)

The photos are ALREADY sorted by weather into folders — there is no
labels file (no train.json) in this dataset. The folder name IS the
label, so this script only has to rename the folders to our class
names and copy the photos:

    Cloudy  -> cloudy
    Fog     -> foggy
    Rainy   -> rainy
    Shine   -> sunny
    Snow    -> snowy

Sand and Sunrise are extra classes we do not need, so the script
skips them and prints how many photos they had.

IMPORTANT: this script deletes the old prepared/ folder first and builds
it again from scratch. That way no photo from an older dataset can
stay behind and mix with the new ones.

WHY "prepared" and not "data"? On Windows, "data" and "DATA" are the
same folder (Windows does not tell upper- and lowercase apart), so an
output folder called "data" would be the same as the DATA/ download
folder — and deleting the old output would delete the download too.
"prepared" is a different name, so it is safe on every computer.

NOTE about resizing and normalisation:
The photos are resized to 224x224 and normalised with the ImageNet mean
and std when the model loads them (see the transforms in train_cnn.py).
We do not rewrite the files here, because the original photos stay
untouched and every script can use its own transforms.
"""

import random
import shutil
from pathlib import Path

from PIL import Image

# The WEATHER folder: this script lives in WEATHER/code/, so the
# project folder is the parent of the code/ folder. All paths below
# are built from it, so the scripts work no matter where you put
# the WEATHER folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The 5 weather classes. Keep this list the same in every file.
# ImageFolder reads the folders in alphabetical order, so this list
# is alphabetical too: cloudy, foggy, rainy, snowy, sunny.
CLASSES = ["cloudy", "foggy", "rainy", "snowy", "sunny"]

# Which Kaggle folder belongs to which of our classes.
# The folder name in the download is the key, our class name is the value.
# "Shine" means sunny, "Fog" means foggy, "Snow" means snowy.
FOLDER_TO_CLASS = {
    "Cloudy": "cloudy",
    "Fog": "foggy",
    "Rainy": "rainy",
    "Shine": "sunny",
    "Snow": "snowy",
}

# Folders in the download that we do NOT use. The script counts their
# photos and prints the numbers, so you can see nothing was lost silently.
IGNORED_FOLDERS = ("Sand", "Sunrise")

# Where the sorted photos go: a folder called "prepared".
# This name is different from "DATA" (uppercase), which holds the
# original Kaggle download. We never change anything inside DATA.
# (Do NOT call the output folder "data": on Windows, "data" and "DATA"
# are the same folder, so cleaning the output would delete the download.)
OUTPUT_DIR = PROJECT_ROOT / "prepared"

# Where the original Kaggle files live.
DATA_DIR = PROJECT_ROOT / "DATA"

# Train / validation / test shares. They must add up to 1.0.
TRAIN_SHARE = 0.70
VAL_SHARE = 0.15
TEST_SHARE = 0.15

# A fixed random seed, so the split is the same every time you run this.
RANDOM_SEED = 42

# Photo file types we accept. We check the ending in lowercase,
# so ".JPG" and ".jpg" both count as the same type.
PHOTO_ENDINGS = (".jpg", ".jpeg", ".png")


def count_photos(folder):
    """Count the photos in a folder (and its subfolders).

    IMPORTANT: we walk through the folder ONCE and check each file's
    ending in lowercase. On Windows, "*.jpg" and "*.JPG" are the same
    file, so counting them separately would count every photo twice.
    """
    count = 0
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in PHOTO_ENDINGS:
            count += 1
    return count


def find_datasets_folder():
    """Find the datasets/ folder with the class folders inside."""
    # Most likely places, in order. We check them one by one.
    candidates = [
        DATA_DIR / "datasets",
        PROJECT_ROOT / "datasets",
    ]
    for folder in candidates:
        if folder.is_dir():
            return folder
    # Sometimes the download has one extra folder level inside
    # (for example DATA/ds-dataset/datasets/), so we also look
    # one level deeper.
    for parent in (DATA_DIR, PROJECT_ROOT):
        if parent.is_dir():
            for folder in parent.glob("*/datasets"):
                if folder.is_dir():
                    return folder
    return None


def is_photo_ok(path):
    """Return True if the file is a real, readable photo."""
    try:
        with Image.open(path) as img:
            img.verify()  # checks the file without loading it fully
        return True
    except Exception:
        return False


def copy_and_check(datasets_folder, all_dir):
    """Copy the photos of our 5 classes into prepared/all/<weather>/ and check them.

    Returns a list of (photo path, weather) for the good photos.
    """
    good = []
    deleted_broken = 0

    for folder_name, weather in FOLDER_TO_CLASS.items():
        source_folder = datasets_folder / folder_name
        if not source_folder.is_dir():
            print(f"WARNING: folder {folder_name}/ was not found, skipping it.")
            continue
        # Collect the photos, sorted so the order is the same every time.
        photos = sorted(
            p for p in source_folder.rglob("*")
            if p.is_file() and p.suffix.lower() in PHOTO_ENDINGS
        )
        print(f"  {folder_name}/ -> {weather}: {len(photos)} photos")
        dest_folder = all_dir / weather
        dest_folder.mkdir(parents=True, exist_ok=True)
        for source in photos:
            dest = dest_folder / source.name
            shutil.copy2(source, dest)
            # Delete broken photos instead of letting them crash training later.
            if not is_photo_ok(dest):
                dest.unlink()
                deleted_broken += 1
                continue
            good.append((dest, weather))

    # Count the folders we ignore, so you can see they were skipped on purpose.
    for folder_name in IGNORED_FOLDERS:
        source_folder = datasets_folder / folder_name
        if source_folder.is_dir():
            print(f"  Skipped folder {folder_name}/: "
                  f"{count_photos(source_folder)} photos (not used)")

    print("Deleted (broken/corrupt):", deleted_broken)
    return good


def print_counts(photos, title):
    """Print how many photos each class has."""
    print(title)
    for weather in CLASSES:
        count = sum(1 for _, label in photos if label == weather)
        print(f"  {weather}: {count}")
    print("  Total:", len(photos))


def split_and_move(photos):
    """Split the photos into train / validation / test and move them.

    The split is stratified: every class keeps the same share
    (70% / 15% / 15%) in every split, so no class is missing anywhere.
    """
    random.seed(RANDOM_SEED)
    for weather in CLASSES:
        class_photos = [path for path, label in photos if label == weather]
        random.shuffle(class_photos)
        n = len(class_photos)
        n_train = int(n * TRAIN_SHARE)
        n_val = int(n * VAL_SHARE)
        splits = {
            "train": class_photos[:n_train],
            "val": class_photos[n_train:n_train + n_val],
            "test": class_photos[n_train + n_val:],
        }
        for split_name, files in splits.items():
            dest_folder = OUTPUT_DIR / split_name / weather
            dest_folder.mkdir(parents=True, exist_ok=True)
            for path in files:
                shutil.move(str(path), str(dest_folder / path.name))

    # The prepared/all/ folders are now empty, so remove them.
    all_dir = OUTPUT_DIR / "all"
    if all_dir.is_dir():
        shutil.rmtree(all_dir)

    # Print the final result.
    print("\nFinal split:")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name}:")
        for weather in CLASSES:
            folder = OUTPUT_DIR / split_name / weather
            count = len(list(folder.glob("*"))) if folder.is_dir() else 0
            print(f"    {weather}: {count}")


def main():
    print("Step 1 — prepare the data")
    print()

    datasets_folder = find_datasets_folder()
    if datasets_folder is None:
        print("ERROR: I could not find the datasets/ folder.")
        print("Download the Kaggle dataset (DS Dataset) and make sure")
        print("the folder looks like this:")
        print("    WEATHER/DATA/datasets/Cloudy/")
        print("    WEATHER/DATA/datasets/Fog/")
        print("    WEATHER/DATA/datasets/Rainy/")
        print("    WEATHER/DATA/datasets/Shine/")
        print("    WEATHER/DATA/datasets/Snow/")
        return
    print("Photos folder:", datasets_folder)
    print()

    # Delete the old prepared/ folder first, so no photo from an older
    # dataset can stay behind and mix with the new ones.
    # This is safe: "prepared" is a different folder from DATA/,
    # so the download is never touched.
    if OUTPUT_DIR.is_dir():
        print("Removing the old prepared/ folder...")
        shutil.rmtree(OUTPUT_DIR)
    print()

    # Copy the photos into prepared/all/<weather>/ and check each one.
    print("Copying photos (folder name -> class):")
    all_dir = OUTPUT_DIR / "all"
    good = copy_and_check(datasets_folder, all_dir)
    print()
    print_counts(good, "Photos per class (after checks):")
    print()
    if not good:
        print("ERROR: no good photos were found. Nothing to split.")
        return

    # Split into train / validation / test and move the photos there.
    split_and_move(good)

    print()
    print("Done! Your data is ready in the prepared/ folder:")
    print("    prepared/train/  (for training)")
    print("    prepared/val/    (to check the model while it trains)")
    print("    prepared/test/   (only for the final test)")


if __name__ == "__main__":
    main()
