
import random
import shutil
from pathlib import Path

from tqdm import tqdm
from PIL import Image

# Configuration
RAW_DIR = Path("dataset/raw/color")
PROCESSED_DIR = Path("dataset/processed")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)


def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def prepare_dataset():
    if not RAW_DIR.exists():
        print(f"Dataset folder not found: {RAW_DIR}")
        return

    classes = [
        folder for folder in RAW_DIR.iterdir()
        if folder.is_dir()
    ]

    if not classes:
        print("No class folders found!")
        return

    # Collect all image paths
    all_images = []

    print("\nScanning dataset...")

    for class_folder in classes:
        images = []

        for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
            images.extend(class_folder.glob(ext))

        for image_path in images:
            all_images.append((image_path, class_folder.name))

    total_images = len(all_images)

    print(f"Total images found: {total_images}")

    if total_images == 0:
        print("No images found!")
        return

    # Shuffle images
    random.shuffle(all_images)

    # Create output folders
    for split in ["train", "val", "test"]:
        for class_folder in classes:
            (PROCESSED_DIR / split / class_folder.name).mkdir(
                parents=True, exist_ok=True
            )

    valid_count = 0
    invalid_count = 0

    print("\nPreparing dataset...\n")

    # Progress bar
    for image_path, class_name in tqdm(
        all_images,
        total=total_images,
        desc="Processing images",
        unit="image"
    ):
        if not is_valid_image(image_path):
            invalid_count += 1
            continue

        # Assign split
        index = valid_count
        train_end = int(total_images * TRAIN_RATIO)
        val_end = int(total_images * (TRAIN_RATIO + VAL_RATIO))

        if index < train_end:
            split = "train"
        elif index < val_end:
            split = "val"
        else:
            split = "test"

        destination = (
            PROCESSED_DIR / split / class_name / image_path.name
        )

        shutil.copy2(image_path, destination)
        valid_count += 1

    print("\nDataset preparation completed!")
    print(f"Valid images copied: {valid_count}")
    print(f"Invalid images skipped: {invalid_count}")
    print(f"Output folder: {PROCESSED_DIR}")


if __name__ == "__main__":
    prepare_dataset()
