from pathlib import Path

import joblib
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_FOLDER = PROJECT_ROOT / "models"
MODELS_FOLDER.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_FOLDER / "breast_cancer_ann.keras"
SCALER_PATH = MODELS_FOLDER / "scaler.joblib"

tf.keras.utils.set_random_seed(42)

print("Loading dataset...")

data = load_breast_cancer()
X = data.data
y = data.target

print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Scaling data...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data scaled successfully!")
print("Building Neural Network...")

model = tf.keras.Sequential([
    tf.keras.Input(shape=(30,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

print("Compiling model...")

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
    run_eagerly=True
)

print("Training model...")

for epoch in range(100):
    loss, accuracy = model.train_on_batch(
        X_train_scaled,
        y_train
    )

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/100 - "
            f"loss: {loss:.4f} - "
            f"accuracy: {accuracy:.4f}"
        )

print("Model training completed!")
print("\nTesting model...")

test_probabilities = model(
    X_test_scaled,
    training=False
).numpy().flatten()

test_predictions = (test_probabilities >= 0.5).astype(int)
test_accuracy = accuracy_score(y_test, test_predictions)

print(f"Test accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=data.target_names
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nSaving model and scaler...")

model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print(f"Model saved to {MODEL_PATH}")
print(f"Scaler saved to {SCALER_PATH}")
