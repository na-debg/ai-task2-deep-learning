"""
Optional: the same digit-classification experiment written with PyTorch.
Run this on Colab or a machine with internet/torch installed:
    pip install torch scikit-learn matplotlib

This is provided so the submission also demonstrates familiarity with a
real deep learning framework (PyTorch/TensorFlow), as requested in the
task tools list.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

digits = load_digits()
X, y = digits.data, digits.target
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.net(x)


model = DigitNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 60
batch_size = 32
n = X_train_t.shape[0]

for epoch in range(epochs):
    perm = torch.randperm(n)
    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        xb, yb = X_train_t[idx], y_train_t[idx]

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

    if epoch % 10 == 0 or epoch == epochs - 1:
        with torch.no_grad():
            preds = model(X_test_t).argmax(dim=1)
            acc = accuracy_score(y_test, preds.numpy())
        print(f"Epoch {epoch:2d} | loss={loss.item():.4f} | test_acc={acc:.4f}")

with torch.no_grad():
    final_preds = model(X_test_t).argmax(dim=1)
    final_acc = accuracy_score(y_test, final_preds.numpy())
print("Final PyTorch test accuracy:", final_acc)

torch.save(model.state_dict(), "digit_model.pt")
