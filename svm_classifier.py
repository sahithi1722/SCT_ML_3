import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = "dataset/train"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = (64, 64)

def extract_features(image_path):
    image = Image.open(image_path).convert("L")
    image = ImageOps.fit(image, IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.uint8)

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
    return features

print("=" * 55)
print("SKILLCRAFT TECHNOLOGY - TASK 3")
print("SVM CAT AND DOG IMAGE CLASSIFICATION")
print("=" * 55)

X = []
y = []

print("\nLoading and extracting image features...")

for label, pattern in [(0, "cat.*.jpg"), (1, "dog.*.jpg")]:
    files = glob.glob(os.path.join(DATA_DIR, pattern))

    for file in files:
        try:
            X.append(extract_features(file))
            y.append(label)
        except Exception as error:
            print("Skipping invalid image:", file, error)

X = np.asarray(X)
y = np.asarray(y)

if len(X) < 20 or len(np.unique(y)) != 2:
    raise ValueError("Not enough valid cat and dog images.")

print("Total images:", len(X))
print("Cat images:", np.sum(y == 0))
print("Dog images:", np.sum(y == 1))
print("Feature extraction completed!")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining SVM classifier...")

model = LinearSVC(
    C=1.0,
    random_state=42,
    max_iter=10000
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
report = classification_report(
    y_test,
    predictions,
    target_names=["Cat", "Dog"]
)
print(report)

# Save trained model
joblib.dump(model, os.path.join(MODEL_DIR, "svm_cat_dog_model.pkl"))

# Confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cat", "Dog"],
    yticklabels=["Cat", "Dog"]
)
plt.title("SVM Cat vs Dog Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# Accuracy graph
plt.figure(figsize=(6, 4))
plt.bar(["SVM Accuracy"], [accuracy * 100])
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("SVM Model Test Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy.png"), dpi=300)
plt.close()

# Save metrics
with open(os.path.join(OUTPUT_DIR, "model_metrics.txt"), "w") as file:
    file.write("SVM CAT VS DOG CLASSIFICATION\n")
    file.write(f"Total images: {len(X)}\n")
    file.write(f"Training images: {len(X_train)}\n")
    file.write(f"Testing images: {len(X_test)}\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

print("\nModel saved in models folder.")
print("Graphs and metrics saved in outputs folder.")
print("\nPROJECT COMPLETED SUCCESSFULLY!")
