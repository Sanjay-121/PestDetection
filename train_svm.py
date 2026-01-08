import os
import cv2
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Define dataset path
dataset_path = "D:\\svm\\dataset"

# Define class labels
pest_classes = os.listdir(dataset_path)  # Dynamically fetch class names
pest_classes.sort()  # Ensure consistent ordering

# Prepare data
X, y = [], []
for class_index, pest_name in enumerate(pest_classes):
    class_path = os.path.join(dataset_path, pest_name)
    for image_name in os.listdir(class_path):
        image_path = os.path.join(class_path, image_name)

        # Read image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Skipping {image_path}: Cannot read image!")
            continue

        # Resize to 64x64, apply Gaussian Blur & histogram equalization
        img = cv2.resize(img, (64, 64))
        img = cv2.GaussianBlur(img, (5, 5), 0)  # Reduce noise
        img = cv2.equalizeHist(img)  # Improve contrast

        # Flatten image & normalize
        X.append(img.flatten() / 255.0)
        y.append(class_index)

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

# Split dataset into training & testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM model with RBF kernel for better accuracy
svm = SVC(kernel="rbf", C=10, gamma=0.01, probability=True)
svm.fit(X_train, y_train)

# Evaluate model accuracy
y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model
joblib.dump(svm, "svm_pest_model.pkl")
print("Model saved successfully as svm_pest_model.pkl")
