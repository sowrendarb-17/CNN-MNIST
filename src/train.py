
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split

from model import EuroSAT_CNN


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
RESULTS_DIR = MODEL_DIR / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("EUROSAT CNN TRAINING")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 4. FIND DATASET
# ==========================================

EXPECTED_CLASSES = {
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
}

DATASET_DIR = None

for root, dirs, files in os.walk(DATA_ROOT):

    if EXPECTED_CLASSES.issubset(set(dirs)):

        DATASET_DIR = Path(root)
        break

if DATASET_DIR is None:

    raise FileNotFoundError(
        "EuroSAT dataset not found inside data folder!"
    )

print("\nDataset:", DATASET_DIR)


# ==========================================
# 5. LOAD DATASET
# ==========================================

raw_dataset = datasets.ImageFolder(
    root=str(DATASET_DIR)
)

class_names = raw_dataset.classes

targets = np.array(raw_dataset.targets)

NUM_CLASSES = len(class_names)

print("\nTotal Images:", len(raw_dataset))
print("Total Classes:", NUM_CLASSES)
print("Classes:", class_names)

if NUM_CLASSES != 10:
    raise ValueError("Expected exactly 10 EuroSAT classes!")


# ==========================================
# 6. CLASS DISTRIBUTION
# ==========================================

class_counts = Counter(targets)

distribution = pd.DataFrame({

    "Class": class_names,

    "Images": [
        class_counts[i]
        for i in range(NUM_CLASSES)
    ]

})

print("\nClass Distribution:")
print(distribution.to_string(index=False))


# ==========================================
# 7. DATASET SPLITTING
# ==========================================

indices = np.arange(len(raw_dataset))

train_idx, temp_idx = train_test_split(

    indices,

    test_size=0.30,

    stratify=targets,

    random_state=SEED

)

val_idx, test_idx = train_test_split(

    temp_idx,

    test_size=0.50,

    stratify=targets[temp_idx],

    random_state=SEED

)

print("\nDataset Splitting")

print("Training Images:", len(train_idx))
print("Validation Images:", len(val_idx))
print("Testing Images:", len(test_idx))


# ==========================================
# 8. DATA AUGMENTATION
# ==========================================

train_transform = transforms.Compose([

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomVerticalFlip(p=0.5),

    transforms.RandomChoice([

        transforms.RandomRotation((0, 0)),

        transforms.RandomRotation((90, 90)),

        transforms.RandomRotation((180, 180)),

        transforms.RandomRotation((270, 270))

    ]),

    transforms.ToTensor(),

    transforms.Normalize(

        [0.5, 0.5, 0.5],

        [0.5, 0.5, 0.5]

    )

])


eval_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(

        [0.5, 0.5, 0.5],

        [0.5, 0.5, 0.5]

    )

])

print("\nTransformations configured!")


# ==========================================
# 9. CREATE DATASETS
# ==========================================

train_full = datasets.ImageFolder(

    root=str(DATASET_DIR),

    transform=train_transform

)

eval_full = datasets.ImageFolder(

    root=str(DATASET_DIR),

    transform=eval_transform

)

train_dataset = Subset(

    train_full,

    train_idx.tolist()

)

val_dataset = Subset(

    eval_full,

    val_idx.tolist()

)

test_dataset = Subset(

    eval_full,

    test_idx.tolist()

)

print("Datasets created successfully!")


# ==========================================
# 10. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

print("\nDataLoaders Created")

print("Training Batches:", len(train_loader))

print("Validation Batches:", len(val_loader))

print("Testing Batches:", len(test_loader))


# ==========================================
# 11. INITIALIZE CNN MODEL
# ==========================================

model = EuroSAT_CNN(

    num_classes=NUM_CLASSES

).to(device)

print("\nCNN Model Initialized")

print(model)


# ==========================================
# 12. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY

)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=2

)


# ==========================================
# 13. TRAINING CONFIGURATION
# ==========================================

best_val_loss = float("inf")

early_stop_counter = 0

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_model_path = (
    CHECKPOINT_DIR / "eurosat_best_model.pth"
)

print("\nStarting Training...")


# ==========================================
# 14. TRAINING LOOP
# ==========================================

for epoch in range(EPOCHS):

    # ---------------- TRAINING ----------------

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    train_loss = running_loss / total

    train_acc = 100 * correct / total


    # ---------------- VALIDATION ----------------

    model.eval()

    val_running_loss = 0.0

    val_correct = 0

    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_running_loss += (
                loss.item() * images.size(0)
            )

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()

    val_loss = val_running_loss / val_total

    val_acc = 100 * val_correct / val_total


    # ---------------- SAVE METRICS ----------------

    train_losses.append(train_loss)

    val_losses.append(val_loss)

    train_accuracies.append(train_acc)

    val_accuracies.append(val_acc)


    # ---------------- LEARNING RATE ----------------

    scheduler.step(val_loss)


    # ---------------- SAVE BEST MODEL ----------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        early_stop_counter = 0

        torch.save({

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "best_val_loss": best_val_loss,

            "class_names": class_names,

            "num_classes": NUM_CLASSES,

            "image_size": IMAGE_SIZE

        }, best_model_path)

        status = "Best model saved"

    else:

        early_stop_counter += 1

        status = (
            f"No improvement: "
            f"{early_stop_counter}/{PATIENCE}"
        )


    # ---------------- PRINT RESULTS ----------------

    current_lr = optimizer.param_groups[0]["lr"]

    print(

        f"\nEpoch [{epoch+1}/{EPOCHS}]"

        f"\nTrain Loss: {train_loss:.4f}"

        f"\nTrain Accuracy: {train_acc:.2f}%"

        f"\nValidation Loss: {val_loss:.4f}"

        f"\nValidation Accuracy: {val_acc:.2f}%"

        f"\nLearning Rate: {current_lr:.6f}"

        f"\nStatus: {status}"

    )


    # ---------------- EARLY STOPPING ----------------

    if early_stop_counter >= PATIENCE:

        print("\nEarly stopping triggered!")

        break


print("\nTraining Completed!")


# ==========================================
# 15. SAVE TRAINING HISTORY
# ==========================================

history = pd.DataFrame({

    "Epoch": range(1, len(train_losses) + 1),

    "Train Loss": train_losses,

    "Validation Loss": val_losses,

    "Train Accuracy": train_accuracies,

    "Validation Accuracy": val_accuracies

})

history_path = RESULTS_DIR / "training_history.csv"

history.to_csv(history_path, index=False)

print("\nTraining history saved:", history_path)


# ==========================================
# 16. PLOT TRAINING CURVES
# ==========================================

plt.figure(figsize=(14, 5))


# Loss Graph

plt.subplot(1, 2, 1)

plt.plot(

    range(1, len(train_losses) + 1),

    train_losses,

    label="Training Loss"

)

plt.plot(

    range(1, len(val_losses) + 1),

    val_losses,

    label="Validation Loss"

)

plt.title("Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)


# Accuracy Graph

plt.subplot(1, 2, 2)

plt.plot(

    range(1, len(train_accuracies) + 1),

    train_accuracies,

    label="Training Accuracy"

)

plt.plot(

    range(1, len(val_accuracies) + 1),

    val_accuracies,

    label="Validation Accuracy"

)

plt.title("Training vs Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.legend()

plt.grid(True)


plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "training_curves.png",

    dpi=300

)

plt.show()


# ==========================================
# 17. TRAINING SUMMARY
# ==========================================

print("\n" + "=" * 50)

print("EUROSAT TRAINING SUMMARY")

print("=" * 50)

print("Best Validation Loss:", best_val_loss)

print("Total Epochs Completed:", len(train_losses))

print("Best Model:", best_model_path)

print("Training History:", history_path)

print("Training Curves:", RESULTS_DIR / "training_curves.png")

print("=" * 50)
