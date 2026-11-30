
from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

# Actual PlantVillage disease dataset
SOURCE = Path(r"C:\Users\Dell\Downloads\data\raw\color")
DEST = Path("dataset/processed")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Verify source
if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset folder not found: {SOURCE}")

# Remove old processed dataset completely
if DEST.exists():
    shutil.rmtree(DEST)

# Create clean folders
for split in ["train", "val", "test"]:
    (DEST / split).mkdir(parents=True, exist_ok=True)

class_folders = sorted(
    folder for folder in SOURCE.iterdir() if folder.is_dir()
)

print("Total disease classes:", len(class_folders))

if len(class_folders) != 38:
    raise ValueError(
        f"Expected 38 classes, but found {len(class_folders)}"
    )

for class_dir in class_folders:

    images = [
        file for file in class_dir.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(images) < 3:
        print("Skipping insufficient class:", class_dir.name)
        continue

    # 70% training, 30% temporary
    train_files, temp_files = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )

    # Divide remaining 30% equally
    val_files, test_files = train_test_split(
        temp_files,
        test_size=0.50,
        random_state=42
    )

    for split_name, files in [
        ("train", train_files),
        ("val", val_files),
        ("test", test_files)
    ]:

        target_folder = DEST / split_name / class_dir.name
        target_folder.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(file, target_folder / file.name)

    print(
        f"{class_dir.name} | "
        f"Train: {len(train_files)} | "
        f"Validation: {len(val_files)} | "
        f"Test: {len(test_files)}"
    )

print("\nDataset splitting completed successfully.")

# Final verification
for split in ["train", "val", "test"]:
    count = len([
        p for p in (DEST / split).iterdir() if p.is_dir()
    ])
    print(f"{split} classes: {count}")
