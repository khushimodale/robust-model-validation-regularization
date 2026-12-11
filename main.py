import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

# Split into training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Split temporary data into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42,
    stratify=y_temp
)

# Scale the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("Dataset loaded successfully!")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Features:", X_train.shape[1])

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Baseline Neural Network
baseline_model = Sequential([
    Dense(64, activation="relu", input_shape=(30,)),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

baseline_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nBaseline Neural Network created!")
baseline_model.summary()

# Train Baseline Model
baseline_history = baseline_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

print("\nBaseline Model Training Completed!")

from tensorflow.keras.layers import Dropout

# Dropout Regularized Model
dropout_model = Sequential([
    Dense(64, activation="relu", input_shape=(30,)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

dropout_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nDropout Model Created!")
dropout_model.summary()

# Train Dropout Model
dropout_history = dropout_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

print("\nDropout Model Training Completed!")

from tensorflow.keras.regularizers import l2

# L2 Regularized Model
l2_model = Sequential([
    Dense(64, activation="relu",
          kernel_regularizer=l2(0.001),
          input_shape=(30,)),
    Dense(32, activation="relu",
          kernel_regularizer=l2(0.001)),
    Dense(1, activation="sigmoid")
])

l2_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nL2 Regularization Model Created!")
l2_model.summary()

# Train L2 Model
l2_history = l2_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

print("\nL2 Regularization Model Training Completed!")

from sklearn.metrics import accuracy_score

# Evaluate all models on test data
baseline_loss, baseline_accuracy = baseline_model.evaluate(
    X_test, y_test, verbose=0
)

dropout_loss, dropout_accuracy = dropout_model.evaluate(
    X_test, y_test, verbose=0
)

l2_loss, l2_accuracy = l2_model.evaluate(
    X_test, y_test, verbose=0
)

print("\n===== MODEL TEST RESULTS =====")

print("Baseline Accuracy:", round(baseline_accuracy, 4))
print("Dropout Accuracy:", round(dropout_accuracy, 4))
print("L2 Accuracy:", round(l2_accuracy, 4))

print("\nBaseline Loss:", round(baseline_loss, 4))
print("Dropout Loss:", round(dropout_loss, 4))
print("L2 Loss:", round(l2_loss, 4))

# Plot Learning Curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(baseline_history.history["loss"], label="Baseline Training")
plt.plot(baseline_history.history["val_loss"], label="Baseline Validation")
plt.title("Baseline Model")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(dropout_history.history["loss"], label="Dropout Training")
plt.plot(dropout_history.history["val_loss"], label="Dropout Validation")
plt.title("Dropout Model")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("learning_curves.png")
plt.show()

# L2 Regularization Learning Curve
plt.figure(figsize=(8, 5))

plt.plot(l2_history.history["loss"], label="L2 Training Loss")
plt.plot(l2_history.history["val_loss"], label="L2 Validation Loss")

plt.title("L2 Regularization Model")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("l2_learning_curve.png")
plt.show()

print("L2 Learning Curve Saved!")

# Compare Test Accuracy
models = ["Baseline", "Dropout", "L2"]

accuracies = [
    baseline_accuracy,
    dropout_accuracy,
    l2_accuracy
]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)

plt.title("Test Accuracy Comparison")
plt.xlabel("Regularization Techniques")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.01, f"{value:.3f}", ha="center")

plt.savefig("model_comparison.png")
plt.show()

print("Model Comparison Graph Saved!")
