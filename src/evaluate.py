
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

import torch

from torch.utils.data import DataLoader, Subset

from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from model import EuroSAT_CNN


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

IMAGE_SIZE = 64
BATCH_SIZE = 32


# ==========================================
# 2. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data"

MODEL_DIR = PROJECT_ROOT / "models"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

RESULTS_DIR = MODEL_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "eurosat_best_model.pth"


# ==========================================
# 3. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("EUROSAT CNN MODEL EVALUATION")
print("=" * 50)

print("Device:", device)

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 4. CHECK MODEL CHECKPOINT
# ==========================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        "Trained model not found! Run train.py first."
    )

print("\nCheckpoint found:", MODEL_PATH)


# ==========================================
# 5. FIND DATASET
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
        "EuroSAT dataset not found!"
    )


# ==========================================
# 6. LOAD CHECKPOINT
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

class_names = checkpoint["class_names"]

NUM_CLASSES = checkpoint["num_classes"]

print("\nBest Training Epoch:", checkpoint["epoch"])

print("Best Validation Loss:", checkpoint["best_val_loss"])

print("Classes:", class_names)


# ==========================================
# 7. LOAD DATASET
# ==========================================

eval_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(

        [0.5, 0.5, 0.5],

        [0.5, 0.5, 0.5]

    )

])

raw_dataset = datasets.ImageFolder(

    root=str(DATASET_DIR),

    transform=eval_transform

)

if raw_dataset.classes != class_names:

    raise ValueError(
        "Dataset class order does not match trained model!"
    )

targets = np.array(raw_dataset.targets)

indices = np.arange(len(raw_dataset))


# ==========================================
# 8. RECREATE TEST SPLIT
# ==========================================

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

test_dataset = Subset(

    raw_dataset,

    test_idx.tolist()

)

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=torch.cuda.is_available()

)

print("\nTest Images:", len(test_dataset))

print("Test Batches:", len(test_loader))


# ==========================================
# 9. LOAD CNN MODEL
# ==========================================

model = EuroSAT_CNN(

    num_classes=NUM_CLASSES

).to(device)

model.load_state_dict(

    checkpoint["model_state_dict"]

)

model.eval()

print("\nTrained CNN loaded successfully!")


# ==========================================
# 10. MODEL PREDICTIONS
# ==========================================

all_predictions = []

all_labels = []

all_confidences = []

test_loss = 0.0

criterion = torch.nn.CrossEntropyLoss()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        test_loss += loss.item() * images.size(0)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidences, predictions = torch.max(
            probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_confidences.extend(
            confidences.cpu().numpy()
        )


# ==========================================
# 11. CALCULATE TEST METRICS
# ==========================================

test_loss = test_loss / len(test_dataset)

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
) * 100

correct_predictions = np.sum(
    np.array(all_labels) == np.array(all_predictions)
)

total_predictions = len(all_labels)

print("\n" + "=" * 50)

print("FINAL TEST RESULTS")

print("=" * 50)

print(f"Test Loss       : {test_loss:.4f}")

print(f"Test Accuracy   : {test_accuracy:.2f}%")

print(f"Correct         : {correct_predictions}")

print(f"Incorrect       : {total_predictions - correct_predictions}")

print(f"Total Images    : {total_predictions}")


# ==========================================
# 12. CLASSIFICATION REPORT
# ==========================================

report = classification_report(

    all_labels,

    all_predictions,

    labels=list(range(NUM_CLASSES)),

    target_names=class_names,

    digits=4,

    zero_division=0

)

print("\nCLASSIFICATION REPORT")

print(report)

report_path = RESULTS_DIR / "classification_report.txt"

with open(report_path, "w") as file:

    file.write(report)


# ==========================================
# 13. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(

    all_labels,

    all_predictions,

    labels=list(range(NUM_CLASSES))

)

fig, ax = plt.subplots(figsize=(12, 10))

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names

)

disp.plot(

    cmap="Blues",

    xticks_rotation=45,

    values_format="d",

    ax=ax

)

plt.title("EuroSAT CNN - Confusion Matrix")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "confusion_matrix.png",

    dpi=300

)

plt.show()


# ==========================================
# 14. SAVE PREDICTION RESULTS
# ==========================================

prediction_data = pd.DataFrame({

    "Actual": [
        class_names[i] for i in all_labels
    ],

    "Predicted": [
        class_names[i] for i in all_predictions
    ],

    "Confidence": all_confidences,

    "Correct": [
        actual == predicted
        for actual, predicted
        in zip(all_labels, all_predictions)
    ]

})

prediction_path = RESULTS_DIR / "predictions.csv"

prediction_data.to_csv(

    prediction_path,

    index=False

)

print("\nPrediction results saved:", prediction_path)


# ==========================================
# 15. VISUALIZE SAMPLE PREDICTIONS
# ==========================================

images, labels = next(iter(test_loader))

images_gpu = images.to(device)

model.eval()

with torch.no_grad():

    outputs = model(images_gpu)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    confidences, predictions = torch.max(
        probabilities,
        dim=1
    )


fig, axes = plt.subplots(

    2,

    5,

    figsize=(16, 8)

)

for i, ax in enumerate(axes.flat):

    image = images[i].permute(1, 2, 0)

    # Reverse normalization

    image = image * 0.5 + 0.5

    image = image.clamp(0, 1)

    actual = class_names[labels[i].item()]

    predicted = class_names[
        predictions[i].item()
    ]

    confidence = confidences[i].item() * 100

    color = (
        "green"
        if actual == predicted
        else "red"
    )

    ax.imshow(image)

    ax.set_title(

        f"Actual: {actual}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence:.2f}%",

        color=color,

        fontsize=9

    )

    ax.axis("off")


plt.suptitle(

    "EuroSAT CNN - Sample Predictions",

    fontsize=16

)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "sample_predictions.png",

    dpi=300

)

plt.show()


# ==========================================
# 16. SAVE EVALUATION SUMMARY
# ==========================================

summary = {

    "Dataset": "EuroSAT RGB",

    "Total Test Images": total_predictions,

    "Correct Predictions": int(correct_predictions),

    "Incorrect Predictions": int(
        total_predictions - correct_predictions
    ),

    "Test Accuracy": float(test_accuracy),

    "Test Loss": float(test_loss),

    "Best Training Epoch": int(checkpoint["epoch"]),

    "Best Validation Loss": float(
        checkpoint["best_val_loss"]
    )

}

summary_df = pd.DataFrame(

    [summary]

)

summary_path = RESULTS_DIR / "evaluation_summary.csv"

summary_df.to_csv(

    summary_path,

    index=False

)


# ==========================================
# 17. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 50)

print("EUROSAT CNN EVALUATION COMPLETED")

print("=" * 50)

print("\nSaved Results:")

print("1. Classification Report")

print("2. Confusion Matrix")

print("3. Sample Predictions")

print("4. Prediction CSV")

print("5. Evaluation Summary CSV")

print("\nResults Folder:", RESULTS_DIR)

print("=" * 50)
