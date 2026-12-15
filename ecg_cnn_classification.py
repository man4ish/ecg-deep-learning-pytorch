
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

# =====================================================
# 1. Configuration
# =====================================================

torch.manual_seed(42)
np.random.seed(42)

N = 600
N_LEADS = 12
N_SAMPLES = 5000
FS = 500
BATCH_SIZE = 16
EPOCHS = 5

CLASS_NAMES = {
    0: "Normal-like",
    1: "Abnormal-like"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# 2. Generate synthetic ECG data
# =====================================================

def generate_ecg(n_samples=600):

    X = torch.zeros(n_samples, 12, 5000)
    y = torch.randint(0, 2, (n_samples,))

    t = torch.arange(5000) / 500.0

    lead_scales = torch.linspace(0.5, 1.2, 12)

    for i in range(n_samples):

        # Class 0: narrow QRS, positive T wave
        # Class 1: wider QRS, inverted T wave

        if y[i] == 0:
            qrs_width = 0.018
            t_amplitude = 0.25
        else:
            qrs_width = 0.040
            t_amplitude = -0.25

        signal = torch.zeros(5000)

        # Approximately one heartbeat per second
        for beat in torch.arange(0.8, 9.8, 1.0):

            qrs_center = beat
            t_center = beat + 0.30

            qrs = torch.exp(
                -0.5 * ((t - qrs_center) / qrs_width) ** 2
            )

            t_wave = t_amplitude * torch.exp(
                -0.5 * ((t - t_center) / 0.07) ** 2
            )

            signal += qrs + t_wave

        # Baseline variation and noise
        baseline = 0.03 * torch.sin(2 * np.pi * 0.5 * t)
        noise = 0.08 * torch.randn(5000)

        signal = signal + baseline + noise

        # Generate 12 lead signals
        for lead in range(12):
            X[i, lead] = signal * lead_scales[lead]

    return X, y


print("\nGenerating synthetic ECG data...")

X, y = generate_ecg(N)

print("ECG matrix:", X.shape)
print("Labels:", y.shape)
print("Class counts:", torch.bincount(y))

print("\nClass mapping:")
for label, name in CLASS_NAMES.items():
    print(f"{label}: {name}")


# =====================================================
# 3. Stratified training and validation split
# =====================================================

indices = np.arange(N)

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y.numpy()
)

train_idx = torch.as_tensor(train_idx)
val_idx = torch.as_tensor(val_idx)

X_train = X[train_idx]
X_val = X[val_idx]

y_train = y[train_idx]
y_val = y[val_idx]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))

print("Training class counts:", torch.bincount(y_train))
print("Validation class counts:", torch.bincount(y_val))

print("Training batches per epoch:", len(train_loader))
print("Validation batches:", len(val_loader))


# =====================================================
# 4. Define ECG CNN
# =====================================================

class ECGNet(nn.Module):

    def __init__(self, n_leads=12, n_classes=2):
        super().__init__()

        self.conv_block = nn.Sequential(

            # First convolution: 12 -> 32
            nn.Conv1d(
                n_leads, 32,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Second convolution: 32 -> 64
            nn.Conv1d(
                32, 64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Third convolution: 64 -> 128
            nn.Conv1d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            # Reduce time dimension to 1
            nn.AdaptiveAvgPool1d(1)
        )

        # Two output logits:
        # Class 0 = Normal-like
        # Class 1 = Abnormal-like
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):

        features = self.conv_block(x)

        features = features.squeeze(-1)

        logits = self.classifier(features)

        return logits


model = ECGNet().to(device)

print("\nCNN architecture:")
print(model)

print(
    "\nTotal parameters:",
    sum(p.numel() for p in model.parameters())
)


# =====================================================
# 5. Inspect tensor dimensions
# =====================================================

print("\nTENSOR DIMENSION MATRIX")

with torch.no_grad():

    sample = X[:2].to(device)

    print("Input:", sample.shape)

    for name, layer in model.conv_block.named_children():

        sample = layer(sample)

        print(
            f"{name:>3} | "
            f"{layer.__class__.__name__:>20} | "
            f"{list(sample.shape)}"
        )

    sample = sample.squeeze(-1)
    print("Squeeze:", sample.shape)

    sample = model.classifier(sample)
    print("Classifier:", sample.shape)


# =====================================================
# 6. Loss function and optimizer
# =====================================================

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# =====================================================
# 7. CNN training loop
# =====================================================

print("\nSTARTING CNN TRAINING")

for epoch in range(EPOCHS):

    model.train()

    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        logits = model(xb)

        # Calculate classification loss
        loss = loss_fn(logits, yb)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Track training metrics
        train_loss_sum += loss.item() * xb.size(0)

        predicted = logits.argmax(dim=1)

        train_correct += (predicted == yb).sum().item()
        train_total += yb.size(0)

    train_loss = train_loss_sum / train_total
    train_accuracy = train_correct / train_total


    # =================================================
    # 8. Validation after each epoch
    # =================================================

    model.eval()

    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)

            loss = loss_fn(logits, yb)

            val_loss_sum += loss.item() * xb.size(0)

            predicted = logits.argmax(dim=1)

            val_correct += (predicted == yb).sum().item()
            val_total += yb.size(0)

    val_loss = val_loss_sum / val_total
    val_accuracy = val_correct / val_total

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.3f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.3f}"
    )


# =====================================================
# 9. Save trained CNN
# =====================================================

torch.save(model.state_dict(), "ecg_cnn_weights.pt")

print("\nModel saved: ecg_cnn_weights.pt")


# =====================================================
# 10. Evaluate classification on validation data
# =====================================================

print("\nFINAL CLASSIFICATION EVALUATION")

model.eval()

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for xb, yb in val_loader:

        xb = xb.to(device)

        logits = model(xb)

        # Convert logits to class probabilities
        probabilities = torch.softmax(logits, dim=1)

        # Select the class with highest probability
        predictions = logits.argmax(dim=1)

        all_labels.extend(yb.numpy())
        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(probabilities[:, 1].cpu().numpy())


y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)


# =====================================================
# 11. Classification metrics
# =====================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

print("\nClassification metrics")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nDetailed classification report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal-like", "Abnormal-like"],
        zero_division=0
    )
)


# =====================================================
# 12. Confusion matrix and ROC curve
# =====================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

auc = roc_auc_score(y_true, y_prob)

fpr, tpr, thresholds = roc_curve(y_true, y_prob)

print("Confusion Matrix:")
print(cm)

print(f"\nROC-AUC: {auc:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Confusion matrix
im = axes[0].imshow(cm, cmap="Blues")

axes[0].set_title("ECG CNN - Confusion Matrix")
axes[0].set_xlabel("Predicted class")
axes[0].set_ylabel("Actual class")

axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])

axes[0].set_xticklabels(["Normal-like", "Abnormal-like"])
axes[0].set_yticklabels(["Normal-like", "Abnormal-like"])

for i in range(2):
    for j in range(2):
        axes[0].text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            color="black",
            fontsize=12
        )

fig.colorbar(im, ax=axes[0])

# ROC curve
axes[1].plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {auc:.3f}"
)

axes[1].plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

axes[1].set_title("ECG CNN - ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("ecg_cnn_evaluation.png", dpi=150)
plt.show()


# =====================================================
# 13. Visualize ECG signal and CNN feature map
# =====================================================

sample_ecg = X[0]

time = np.arange(N_SAMPLES) / FS

fig, axes = plt.subplots(3, 1, figsize=(13, 10))

# Original Lead I
axes[0].plot(time, sample_ecg[0].numpy())

axes[0].set_title("Original ECG Signal - Lead I")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")

# All 12 leads
axes[1].imshow(
    sample_ecg[:, ::10].numpy(),
    aspect="auto",
    cmap="viridis",
    extent=[0, 10, 12, 0]
)

axes[1].set_title("12-Lead ECG Matrix")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("ECG Lead")

# First convolution feature map
with torch.no_grad():

    first_layer = model.conv_block[0]

    feature_map = first_layer(
        sample_ecg.unsqueeze(0).to(device)
    )

    feature = feature_map[0, 0].cpu().numpy()

feature_time = np.arange(len(feature)) / FS

axes[2].plot(feature_time, feature)

axes[2].set_title("First Conv1D Feature Map - Channel 1")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Feature activation")

plt.tight_layout()
plt.savefig("ecg_cnn_visualization.png", dpi=150)
plt.show()


# =====================================================
# 14. Predict one ECG recording
# =====================================================

with torch.no_grad():

    test_ecg = X_val[0:1].to(device)

    logits = model(test_ecg)

    probabilities = torch.softmax(logits, dim=1)

    prediction = logits.argmax(dim=1).item()

actual = y_val[0].item()

print("\nSINGLE ECG PREDICTION")

print("Predicted class:", prediction)
print("Predicted label:", CLASS_NAMES[prediction])

print("Actual class:", actual)
print("Actual label:", CLASS_NAMES[actual])

print("\nClass probabilities:")

for class_id, probability in enumerate(
    probabilities[0].cpu().numpy()
):
    print(
        f"{CLASS_NAMES[class_id]}: "
        f"{probability:.4f}"
    )


print("\nECG CNN classification workflow completed.")
