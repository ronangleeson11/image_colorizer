import pickle
import tarfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
from torch.utils.data import DataLoader, TensorDataset
import os
import matplotlib.pyplot as plt
import csv

# Open dataset
with tarfile.open("cifar-100-python.tar.gz", "r:gz") as tar:
    train_file = tar.extractfile("cifar-100-python/train")
    test_file = tar.extractfile("cifar-100-python/test")
    train_data = pickle.load(train_file, encoding="latin1")
    test_data = pickle.load(test_file, encoding="latin1")


def to_patches(images):
    # (N, 32, 32, C) -> (N, 64 patches, 16 * C values), 4x4 pixel patches
    N, C = images.shape[0], images.shape[3]
    patches = images.reshape(N, 8, 4, 8, 4, C).transpose(0, 1, 3, 2, 4, 5)
    return patches.reshape(N, 64, 16 * C)


# https://en.wikipedia.org/wiki/YCbCr
def rgb_to_ycc(images):
    # (N, 32, 32, 3) in 0-255 -> y (luminance) (N, 32, 32, 1) and chroma (N, 32, 32, 2)
    rgb = images.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y[..., None], np.stack([cb, cr], axis=-1)


def ycc_to_rgb(y, chroma):
    # y: (..., 1), chroma: (..., 2) -> RGB (..., 3)
    cb, cr = chroma[..., 0:1], chroma[..., 1:2]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=-1)


train_images = train_data["data"].reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1)  # 50000 x 32 x 32 x 3
test_images = test_data["data"].reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1)  # 10000 x 32 x 32 x 3

train_y, train_chroma = rgb_to_ycc(train_images)
test_y, test_chroma = rgb_to_ycc(test_images)

train_y_patches = to_patches(train_y)  # 50000 x 64 x 16
train_chroma_patches = to_patches(train_chroma)  # 50000 x 64 x 32
test_y_patches = to_patches(test_y)
test_chroma_patches = to_patches(test_chroma)
test_rgb_patches = to_patches(test_images.astype(np.float32) / 255.0)  # For comparing RGB MSE with older runs

# TODO: Test with both coarse and fine labels and see which is better
raw_train_classes = train_data["coarse_labels"]  # 50000 (one class number for each image)
raw_test_classes = test_data["coarse_labels"]  # 10000 (one class number for each image)

# Model settings
d_model = 128
d_ff = 4 * d_model
h = 4
layers = 4
num_classes = 20

# Inputs are luminance patches, outputs are chrominance patches
Y_class_train = F.one_hot(torch.tensor(raw_train_classes), num_classes=num_classes).float()
Y_class_test = F.one_hot(torch.tensor(raw_test_classes), num_classes=num_classes).float()
X_class_train = torch.tensor(train_y_patches, dtype=torch.float32)  # Y is already between 0 and 1
X_class_test = torch.tensor(test_y_patches, dtype=torch.float32)


def positional_encoding(grid_size):
    pe = torch.zeros(grid_size * grid_size, d_model)
    half = d_model // 2  # Row information is encoded in first half of entries, column information in the second
    for row in range(grid_size):
        for col in range(grid_size):
            pos = row * grid_size + col
            for i in range(0, half, 2):
                row_theta = row / (10000 ** (i / half))
                col_theta = col / (10000 ** (i / half))
                pe[pos, i] = np.sin(row_theta)  # Evens are sin
                pe[pos, i + 1] = np.cos(row_theta)  # Odds are cos
                pe[pos, half + i] = np.sin(col_theta)
                pe[pos, half + i + 1] = np.cos(col_theta)

    return pe.unsqueeze(0)  # For batch dim of 1


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()

        self.embedding = nn.Linear(16, d_model)

        self.register_buffer("pe", positional_encoding(8), persistent=False)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.encoder_layers = nn.ModuleList()
        for i in range(layers):
            self.encoder_layers.append(nn.TransformerEncoderLayer(d_model=d_model, nhead=h, dim_feedforward=d_ff, batch_first=True))

        self.output_layer = nn.Linear(d_model, num_classes)

    def forward(self, x):
        out = self.embedding(x) + self.pe

        cls = self.cls_token.expand(out.shape[0], -1, -1)  # Give each image in the batch its own CLS token

        out = torch.cat([cls, out], dim=1)

        for encoder in self.encoder_layers:
            out = encoder(out)

        return self.output_layer(out[:, 0])  # Only return the class scores


Y_color_train = torch.tensor(train_chroma_patches, dtype=torch.float32)
Y_color_test = torch.tensor(test_chroma_patches, dtype=torch.float32)
Y_rgb_test = torch.tensor(test_rgb_patches, dtype=torch.float32)
X_color_train = X_class_train
X_color_test = X_class_test


class Colorizer(nn.Module):
    def __init__(self):
        super(Colorizer, self).__init__()

        self.embedding = nn.Linear(16, d_model)

        self.register_buffer("pe", positional_encoding(8), persistent=False)

        self.class_projection = nn.Linear(num_classes, d_model)

        self.encoder_layers = nn.ModuleList()
        for i in range(layers):
            self.encoder_layers.append(
                nn.TransformerEncoderLayer(d_model=d_model, nhead=h, dim_feedforward=d_ff, batch_first=True))

        self.output_layer = nn.Linear(d_model, 32)  # 16 pixels x 2 chroma channels

    def forward(self, x, class_probabilities):
        out = self.embedding(x) + self.pe

        cls = self.class_projection(class_probabilities).unsqueeze(1)

        out = torch.cat([cls, out], dim=1)

        for encoder in self.encoder_layers:
            out = encoder(out)

        return self.output_layer(out[:, 1:])  # Return output of image patches (not class token)


class ClassifierColorizer(nn.Module):
    def __init__(self, class_mode="predicted"):
        super(ClassifierColorizer, self).__init__()

        print("Instantiating classifier colorizer with mode:", class_mode)
        self.class_mode = class_mode
        self.classifier = Classifier()
        self.colorizer = Colorizer()

    def forward(self, x, y_class=None):
        class_scores = self.classifier(x)

        if self.class_mode == "predicted":
            class_probabilities = torch.softmax(class_scores, dim=-1)
        elif self.class_mode == "none":
            class_probabilities = torch.zeros_like(class_scores)  # Give no class info
        elif self.class_mode == "perfect":  # Give the true label
            class_probabilities = y_class

        return class_scores, self.colorizer(x, class_probabilities)


# Training settings
epochs = 5
batch_size = 128
lr = 3e-4
lr_increase = 1.05
lr_decrease = 0.5
class_loss_weight = 0.5  # Might help if class loss dominates, which is not the final objective
n = 50000  # (max 50000)
vivid_alpha = 8.0  # 0 = plain MSE; higher = vivid pixels matter more. Chroma magnitude maxes out around 0.5
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
losses = []


def weighted_mse(pred, target):
    # Reshape so each pixel has its own (Cb, Cr) pair: (B, 64, 16, 2)
    pred = pred.reshape(-1, 64, 16, 2)  # Use -1 instead of bathc_size, so it resizes automatically if the last batch doens't have all 128
    target = target.reshape(-1, 64, 16, 2)

    # How vivid each target pixel is (0 = gray)
    saturation = target.norm(dim=-1)

    # Vivid pixels get bigger weights; normalize so the loss scale stays like plain MSE
    weights = 1 + vivid_alpha * saturation
    weights = weights / weights.mean()

    error = ((pred - target) ** 2).mean(dim=-1)
    return (weights * error).mean()


def train(model, x, y_color, y_class):
    dataset = TensorDataset(x, y_color, y_class)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    previous_loss = None
    n = len(dataset)

    for epoch in range(epochs):
        start = datetime.now()
        model.train()
        color_total, class_total = 0.0, 0.0

        for xb, yb_color, yb_class in dataloader:
            xb = xb.to(device)
            yb_color = yb_color.to(device)
            yb_class = yb_class.to(device)
            curr_batch_size = xb.size(0)

            class_scores, colors = model(xb, yb_class)

            color_loss = weighted_mse(colors, yb_color)
            class_loss = F.cross_entropy(class_scores, yb_class)
            loss = color_loss + class_loss_weight * class_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            color_total += color_loss.detach().item() * curr_batch_size
            class_total += class_loss.detach().item() * curr_batch_size

        epoch_loss = (color_total + class_loss_weight * class_total) / n
        losses.append(epoch_loss)
        end = datetime.now()

        print(f"Epoch: {epoch + 1}, color loss: {color_total / n}, class loss: {class_total / n}, learning rate: {optimizer.param_groups[0]['lr']}, time: {end - start}s")

        # Bold driver
        if previous_loss is not None:
            optimizer.param_groups[0]["lr"] *= lr_increase if epoch_loss < previous_loss else lr_decrease
        previous_loss = epoch_loss


@torch.no_grad()
def evaluate(model, x, y_chroma, y_rgb, y_class):
    model.eval()
    class_scores, chroma = model(x, y_class)

    chroma_mse = F.mse_loss(chroma, y_chroma).item()

    # Rebuild RGB from the true luminance plus the predicted chroma
    pred_rgb = ycc_to_rgb(x.reshape(-1, 64, 16, 1), chroma.reshape(-1, 64, 16, 2))
    pred_rgb = pred_rgb.clamp(0, 1).reshape(-1, 64, 48)
    rgb_mse = F.mse_loss(pred_rgb, y_rgb).item()

    accuracy = (class_scores.argmax(dim=1) == y_class.argmax(dim=1)).float().mean().item()

    return chroma_mse, rgb_mse, accuracy


USE_PREV_WEIGHTS = False

torch.manual_seed(1234)
model = ClassifierColorizer(class_mode="perfect").to(device)
print("Using device:", device)

if USE_PREV_WEIGHTS:
    print("LOADING PREVIOUS WEIGHTS")
    model.load_state_dict(torch.load("classifier_colorizer.pt", weights_only=True))
else:
    train(model,
          X_color_train[:n].to(device),
          Y_color_train[:n].to(device),
          Y_class_train[:n].to(device))

chroma_mse, rgb_mse, accuracy = evaluate(model,
                                         X_color_test.to(device),
                                         Y_color_test.to(device),
                                         Y_rgb_test.to(device),
                                         Y_class_test.to(device))
print(f"Test chroma MSE: {chroma_mse}")
print(f"Test RGB MSE: {rgb_mse}")
print(f"Test classification accuracy: {accuracy}")

torch.save(model.state_dict(), f"classifier_colorizer_{epochs}_epochs.pt")  # Save previous weights

# Plot training loss over time
mse_csv_path = "training_mse.csv"
with open(mse_csv_path, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "training_mse"])
    for epoch, loss in enumerate(losses):
        writer.writerow([epoch + 1, loss])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(losses) + 1), losses, marker="o")
ax.set_title("Transformer Classifier Colorizer")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE")
plt.tight_layout()
plt.savefig("training_color_mse.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Plot and save images
output_dir = "colorization_results"
os.makedirs(output_dir, exist_ok=True)
num_comparisons = 100

# Generate colorized images
with torch.no_grad():
    for i in range(num_comparisons):
        # Get model output
        grayscale_input = X_color_test[i:i+1].to(device)
        _, predicted_chroma = model(grayscale_input, Y_class_test[i:i+1].to(device))

        # Reshape patches to chroma images
        predicted_chroma = predicted_chroma.cpu().reshape(1, 8, 8, 4, 4, 2)
        predicted_chroma = predicted_chroma.permute(0, 1, 3, 2, 4, 5).reshape(32, 32, 2)

        # Combine with the true luminance to get RGB image
        y = torch.tensor(test_y[i], dtype=torch.float32)  # (32, 32, 1)
        predicted_image = ycc_to_rgb(y, predicted_chroma).clamp(0, 1).numpy()

        # Get original color and grayscale image
        original_image = test_images[i] / 255.0
        grayscale_image = test_y[i, :, :, 0]

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(original_image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(grayscale_image, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Grayscale Input")
        axes[1].axis("off")

        axes[2].imshow(predicted_image)
        axes[2].set_title("Colorized Output")
        axes[2].axis("off")

        plt.tight_layout()

        filename = os.path.join(output_dir, f"comparison_{i+1}.png")
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
