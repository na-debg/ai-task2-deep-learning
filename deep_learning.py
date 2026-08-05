"""
Task 2: Deep Learning - Image Classification
Dataset: sklearn's `digits` dataset (1,797 8x8 grayscale images, 10 classes: 0-9)

NOTE ON TOOLING: this sandbox has no internet access, so PyTorch/TensorFlow
(and internet-hosted datasets like MNIST) can't be installed or downloaded
here. This script builds a real feed-forward neural network from scratch
with NumPy (forward + backprop + mini-batch SGD) to demonstrate the deep
learning fundamentals, then also fits scikit-learn's MLPClassifier as a
production-grade baseline for comparison. An equivalent, ready-to-run
PyTorch script (`digits_pytorch_equivalent.py`) is included so you can run
the same experiment with a real DL framework on Colab or your own machine.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

rng = np.random.default_rng(42)

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
digits = load_digits()
X, y = digits.data, digits.target  # X: (1797, 64) flattened 8x8 images
print("Data shape:", X.shape, "Classes:", np.unique(y))

# Show sample images
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap="gray")
    ax.set_title(f"label={digits.target[i]}")
    ax.axis("off")
plt.suptitle("Sample images from the digits dataset")
plt.tight_layout()
plt.savefig("plots/sample_digits.png", dpi=130)
plt.close()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# One-hot encode targets for the from-scratch network
def one_hot(y, num_classes=10):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out

Y_train_oh = one_hot(y_train)

# ---------------------------------------------------------------
# From-scratch neural network (NumPy): 64 -> 64 -> 32 -> 10
# ---------------------------------------------------------------
class SimpleNN:
    def __init__(self, sizes, lr=0.05):
        self.lr = lr
        self.W = [rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1]))
                   for i in range(len(sizes) - 1)]
        self.b = [np.zeros((1, sizes[i + 1])) for i in range(len(sizes) - 1)]

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_deriv(z):
        return (z > 0).astype(float)

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        activations = [X]
        zs = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            a = self.relu(z)
            zs.append(z)
            activations.append(a)
        z_out = a @ self.W[-1] + self.b[-1]
        a_out = self.softmax(z_out)
        zs.append(z_out)
        activations.append(a_out)
        return activations, zs

    def backward(self, activations, zs, y_true):
        m = y_true.shape[0]
        grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)
        delta = activations[-1] - y_true  # cross-entropy + softmax derivative
        grads_W[-1] = activations[-2].T @ delta / m
        grads_b[-1] = delta.sum(axis=0, keepdims=True) / m
        for l in range(2, len(self.W) + 1):
            delta = (delta @ self.W[-l + 1].T) * self.relu_deriv(zs[-l])
            grads_W[-l] = activations[-l - 1].T @ delta / m
            grads_b[-l] = delta.sum(axis=0, keepdims=True) / m
        for i in range(len(self.W)):
            self.W[i] -= self.lr * grads_W[i]
            self.b[i] -= self.lr * grads_b[i]

    def predict(self, X):
        activations, _ = self.forward(X)
        return np.argmax(activations[-1], axis=1)

    def loss(self, X, y_true):
        activations, _ = self.forward(X)
        preds = np.clip(activations[-1], 1e-12, 1 - 1e-12)
        return -np.mean(np.sum(y_true * np.log(preds), axis=1))


nn = SimpleNN(sizes=[64, 64, 32, 10], lr=0.3)
epochs, batch_size = 60, 32
n = X_train.shape[0]
train_loss_history, test_acc_history = [], []

for epoch in range(epochs):
    perm = rng.permutation(n)
    X_shuf, Y_shuf = X_train[perm], Y_train_oh[perm]
    for start in range(0, n, batch_size):
        xb = X_shuf[start:start + batch_size]
        yb = Y_shuf[start:start + batch_size]
        activations, zs = nn.forward(xb)
        nn.backward(activations, zs, yb)

    train_loss = nn.loss(X_train, Y_train_oh)
    test_acc = accuracy_score(y_test, nn.predict(X_test))
    train_loss_history.append(train_loss)
    test_acc_history.append(test_acc)
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch:2d} | train_loss={train_loss:.4f} | test_acc={test_acc:.4f}")

scratch_test_acc = accuracy_score(y_test, nn.predict(X_test))
print("\nFrom-scratch NumPy NN final test accuracy:", scratch_test_acc)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(train_loss_history, color="#4C72B0")
axes[0].set_title("Training loss (cross-entropy)")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")
axes[1].plot(test_acc_history, color="#55A868")
axes[1].set_title("Test accuracy per epoch")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("accuracy")
plt.tight_layout()
plt.savefig("plots/training_curves.png", dpi=130)
plt.close()

# ---------------------------------------------------------------
# scikit-learn MLPClassifier baseline (production-grade comparison)
# ---------------------------------------------------------------
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
mlp.fit(X_train, y_train)
mlp_pred = mlp.predict(X_test)
mlp_acc = accuracy_score(y_test, mlp_pred)
print("\nsklearn MLPClassifier test accuracy:", mlp_acc)
print(classification_report(y_test, mlp_pred))

cm = confusion_matrix(y_test, mlp_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - MLPClassifier (digits)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=130)
plt.close()

with open("metrics.json", "w") as f:
    json.dump({
        "from_scratch_numpy_nn_test_accuracy": float(scratch_test_acc),
        "sklearn_mlp_test_accuracy": float(mlp_acc),
        "architecture": "64 -> 64 -> 32 -> 10, ReLU + softmax",
        "epochs": epochs,
    }, f, indent=2)

print("\nSaved plots/sample_digits.png, training_curves.png, confusion_matrix.png, metrics.json")
