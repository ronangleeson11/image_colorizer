import csv
import os
import pickle
import tarfile
from datetime import datetime
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

# Enums

class ColorFormat(Enum):
    RGB = "rgb"                    # Predict RGB, given grayscale
    YCC = "ycc"                    # Predict Cb and Cr, given true luminance


class ClassifierMode(Enum):
    PREDICTED = "predicted"        # Use predicted class for colorization
    NONE = "none"                  # Do not use class for colorization
    PERFECT = "perfect"            # Use true class label for colorization

# Model settings

COLOR_FORMAT = ColorFormat.YCC
CLASS_MODE = ClassifierMode.PREDICTED
USE_PREV_WEIGHTS = False  # Uses weights from last training session, if available
D_MODEL = 128
D_FF = 4 * D_MODEL
H = 4
NUM_ENCODER_LAYERS = 4
NUM_CLASSES = 20
torch.manual_seed(1234)

# Training settings

NUM_EPOCHS = 25
BATCH_SIZE = 128
N = 50000                # Max = 50000
LEARNING_RATE = 5e-4
LR_INC = 1.0             # Bold driver
LR_DEC = 1.0
CLASS_LOSS_WEIGHT = 0.5  # How much class loss is included in overall loss
SATURATION_BOOST = 32    # How much more saturation is weighted in loss (0 = regular MSE)

OUT_CHANNELS = 2 if COLOR_FORMAT == ColorFormat.YCC else 3
TAG = f"TCC_{COLOR_FORMAT}_{CLASS_MODE}_{SATURATION_BOOST}_sat_boost_{NUM_EPOCHS}_epochs"  # Appended to output files to prevent overwriting

print(f"Settings:\n- Color format: {COLOR_FORMAT}\n- Class mode: {CLASS_MODE}\n- Saturation boost: {SATURATION_BOOST}")

# Helper functions

def to_patches(images):
    """Convert a set of 32x32 images into 4x4 patches. images: (N, 32, 32, C) -> patches: (N, 64 patches, 16 * C values)"""
    N, C = images.shape[0], images.shape[3]
    patches = images.reshape(N, 8, 4, 8, 4, C).transpose(0, 1, 3, 2, 4, 5)
    return patches.reshape(N, 64, 16 * C)


def rgb_to_ycc(rgb):
    """Convert a set of RGB images to YCC. rgb_images: (N, 32, 32, 3) in [0, 1] -> luminance: (N, 32, 32, 1) [0, 1] and chroma: (N, 32, 32, 2) [-0.5, 0.5]"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b  # Converting between RGB and YCC: https://en.wikipedia.org/wiki/YCbCr
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return lum[..., None], np.stack([cb, cr], axis=-1)


def ycc_to_rgb(lum, chroma):
    """Convert a set of YCC images to RGB. luminance: (..., 1) in [0, 1] and chroma: (..., 2) in [-0.5, 0.5] -> RGB (..., 3) in [0, 1]"""
    cb, cr = chroma[..., 0:1], chroma[..., 1:2]
    r = lum + 1.402 * cr
    g = lum - 0.344136 * cb - 0.714136 * cr
    b = lum + 1.772 * cb
    return torch.cat([r, g, b], dim=-1)

# Open dataset

with tarfile.open("cifar-100-python.tar.gz", "r:gz") as tar:
    train_file = tar.extractfile("cifar-100-python/train")
    test_file = tar.extractfile("cifar-100-python/test")
    train_data = pickle.load(train_file, encoding="latin1")
    test_data = pickle.load(test_file, encoding="latin1")

# Create train and test sets

# Keep RGB values between 0 and 1
train_images = train_data["data"].reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0  # 50000 x 32 x 32 x 3
test_images = test_data["data"].reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0    # 10000 x 32 x 32 x 3

train_lum, train_chroma = rgb_to_ycc(train_images)  # 50000 x 32 x 32 x 1, 50000 x 32 x 32 x 2
test_lum, test_chroma = rgb_to_ycc(test_images)     # 10000 x 32 x 32 x 1, 10000 x 32 x 32 x 2

train_lum_patches = to_patches(train_lum)                      # 50000 x 64 x 16
test_lum_patches = to_patches(test_lum)                        # 10000 x 64 x 16
test_rgb_patches = to_patches(test_images.astype(np.float32))  # 10000 x 64 x 48

if COLOR_FORMAT == ColorFormat.YCC:
    train_target_patches = to_patches(train_chroma)  # 50000 x 64 x 32
    test_target_patches = to_patches(test_chroma)    # 10000 x 64 x 32
else:
    train_target_patches = to_patches(train_images.astype(np.float32))  # 50000 x 64 x 48
    test_target_patches = test_rgb_patches                              # 10000 x 64 x 48 

raw_train_classes = train_data["coarse_labels"]  # 50000 (one class number for each image)
raw_test_classes = test_data["coarse_labels"]    # 10000 (one class number for each image)

Y_class_train = F.one_hot(torch.tensor(raw_train_classes), num_classes=NUM_CLASSES).float()  # 50000 x (20 or 100)
Y_class_test = F.one_hot(torch.tensor(raw_test_classes), num_classes=NUM_CLASSES).float()    # 10000 x (20 or 100)
X_train = torch.tensor(train_lum_patches, dtype=torch.float32)                               # 50000 x 64 x 16
X_test = torch.tensor(test_lum_patches, dtype=torch.float32)                                 # 10000 x 64 x 16
Y_color_train = torch.tensor(train_target_patches, dtype=torch.float32)                      # 50000 x 64 x (32 or 48)
Y_color_test = torch.tensor(test_target_patches, dtype=torch.float32)                        # 10000 x 64 x (32 or 48)
Y_rgb_test = torch.tensor(test_rgb_patches, dtype=torch.float32)                             # 10000 x 64 x 48

# Baseline grayscale prediction
baseline_rgb = torch.tensor(test_lum, dtype=torch.float32).expand(-1, -1, -1, 3)             # 10000 x 32 x 32 x 3
baseline_rmse = F.mse_loss(baseline_rgb, torch.tensor(test_images, dtype=torch.float32)).item() ** 0.5

# Model

def positional_encoding(grid_size):
    pe = torch.zeros(grid_size * grid_size, D_MODEL)
    half = D_MODEL // 2  # Row information is encoded in first half of entries, column information in the second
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

        self.embedding = nn.Linear(16, D_MODEL)

        self.register_buffer("pe", positional_encoding(8), persistent=False)

        self.cls_token = nn.Parameter(torch.randn(1, 1, D_MODEL))

        self.encoder_layers = nn.ModuleList()
        for i in range(NUM_ENCODER_LAYERS):
            self.encoder_layers.append(nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=H, dim_feedforward=D_FF, batch_first=True))

        self.output_layer = nn.Linear(D_MODEL, NUM_CLASSES)


    def forward(self, x):
        out = self.embedding(x) + self.pe

        cls = self.cls_token.expand(out.shape[0], -1, -1)  # Give each image in the batch its own CLS token

        out = torch.cat([cls, out], dim=1)

        for encoder in self.encoder_layers:
            out = encoder(out)

        return self.output_layer(out[:, 0])  # Only return the class scores


class Colorizer(nn.Module):
    def __init__(self):
        super(Colorizer, self).__init__()

        self.embedding = nn.Linear(16, D_MODEL)

        self.register_buffer("pe", positional_encoding(8), persistent=False)

        self.class_projection = nn.Linear(NUM_CLASSES, D_MODEL)

        self.encoder_layers = nn.ModuleList()
        for i in range(NUM_ENCODER_LAYERS):
            self.encoder_layers.append(
                nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=H, dim_feedforward=D_FF, batch_first=True))

        self.output_layer = nn.Linear(D_MODEL, 16 * OUT_CHANNELS)  # 16 pixels x (2 chroma or 3 RGB) channels


    def forward(self, x, class_probabilities):
        out = self.embedding(x) + self.pe

        cls = self.class_projection(class_probabilities).unsqueeze(1)

        out = torch.cat([cls, out], dim=1)

        for encoder in self.encoder_layers:
            out = encoder(out)

        return self.output_layer(out[:, 1:])  # Return output of image patches (skip class token)


class ClassifierColorizer(nn.Module):
    def __init__(self, class_mode):
        super(ClassifierColorizer, self).__init__()

        self.class_mode = class_mode
        self.classifier = Classifier()
        self.colorizer = Colorizer()


    def forward(self, x, y_class=None):
        class_scores = self.classifier(x)

        if self.class_mode == ClassifierMode.PREDICTED:
            class_probabilities = torch.softmax(class_scores, dim=-1)
        elif self.class_mode == ClassifierMode.NONE:
            class_probabilities = torch.zeros_like(class_scores)  # Give no class info
        elif self.class_mode == ClassifierMode.PERFECT:
            class_probabilities = y_class  # Give the true label

        # Return class scores from classifier and colors from colorizer, so both can be trained
        return class_scores, self.colorizer(x, class_probabilities)


def compute_color_loss(pred, target):
    # Reshape to bring back channels (B, 64, 16, out_channels)
    pred = pred.reshape(-1, 64, 16, OUT_CHANNELS)  # Use -1 so it resizes automatically if the last batch isn't full
    target = target.reshape(-1, 64, 16, OUT_CHANNELS)

    error = ((pred - target) ** 2).mean(dim=-1)  # MSE

    if COLOR_FORMAT == ColorFormat.YCC:
        saturation = target.norm(dim=-1)                                    # Saturation for YCC is the norm of the chroma vector
    else:
        saturation = target.max(dim=-1).values - target.min(dim=-1).values  # Saturation for RGB is difference between brightest and dimmest color

    weights = 1 + SATURATION_BOOST * saturation
    weights = weights / weights.mean()

    return (weights * error).mean()


def outputs_to_rgb(true_lum, out):
    """Converts model output to RGB patches. true_luminance (B, 64, 16) and model_output -> RGB_patches (B, 64, 48)"""
    if COLOR_FORMAT == ColorFormat.YCC:
        out = ycc_to_rgb(true_lum.reshape(-1, 64, 16, 1), out.reshape(-1, 64, 16, 2)).reshape(-1, 64, 48)
    return out.clamp(0, 1)


test_rmses = []    # Test RGB RMSE after each epoch
train_losses = []  # Training loss after each epoch
test_losses = []   # Test loss after each epoch
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)


@torch.no_grad()
def evaluate(model, x, y_color, y_rgb, y_class):
    model.eval()
    class_scores, colors = model(x, y_class)

    rgb_mse = F.mse_loss(outputs_to_rgb(x, colors), y_rgb).item()  # Print RGB MSE, even for YCC, for comparison
    class_loss = F.cross_entropy(class_scores, y_class).item()
    test_loss = compute_color_loss(colors, y_color).item() + CLASS_LOSS_WEIGHT * class_loss
    accuracy = (class_scores.argmax(dim=1) == y_class.argmax(dim=1)).float().mean().item()

    return rgb_mse, accuracy, test_loss


def train(model, x, y_color, y_class, x_test, y_color_test, y_rgb_test, y_class_test):
    dataset = TensorDataset(x, y_color, y_class)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    previous_loss = None
    n = len(dataset)

    for epoch in range(NUM_EPOCHS):
        start = datetime.now()
        model.train()
        color_total, class_total = 0.0, 0.0

        for xb, yb_color, yb_class in dataloader:
            xb = xb.to(device)
            yb_color = yb_color.to(device)
            yb_class = yb_class.to(device)
            curr_batch_size = xb.size(0)

            class_scores, colors = model(xb, yb_class)

            color_loss = compute_color_loss(colors, yb_color)
            class_loss = F.cross_entropy(class_scores, yb_class)
            loss = color_loss + CLASS_LOSS_WEIGHT * class_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            color_total += color_loss.detach().item() * curr_batch_size
            class_total += class_loss.detach().item() * curr_batch_size

        epoch_loss = (color_total + CLASS_LOSS_WEIGHT * class_total) / n
        end = datetime.now()

        # Evaluate every epoch
        test_rgb_mse, test_accuracy, test_loss = evaluate(model, x_test, y_color_test, y_rgb_test, y_class_test)
        test_rmse = test_rgb_mse ** 0.5
        test_rmses.append(test_rmse)
        train_losses.append(epoch_loss)
        test_losses.append(test_loss)

        print(f"Epoch: {epoch + 1}, training loss: {epoch_loss}, test loss: {test_loss}, color loss: {color_total / n}, class loss: {class_total / n}, test RGB RMSE: {test_rmse}, test accuracy: {test_accuracy}, learning rate: {optimizer.param_groups[0]['lr']}, time: {end - start}s")

        # Bold driver
        if previous_loss is not None:
            optimizer.param_groups[0]["lr"] *= LR_INC if epoch_loss < previous_loss else LR_DEC
        previous_loss = epoch_loss


model = ClassifierColorizer(CLASS_MODE).to(device)

output_dir = f"results/TCC/results_{TAG}"
os.makedirs(output_dir, exist_ok=True)
weights_path = os.path.join(output_dir, f"weights_{TAG}.pt")

X_test_dev = X_test.to(device)
Y_color_test_dev = Y_color_test.to(device)
Y_rgb_test_dev = Y_rgb_test.to(device)
Y_class_test_dev = Y_class_test.to(device)

if USE_PREV_WEIGHTS:
    print("Loading previous weights")
    model.load_state_dict(torch.load(weights_path, weights_only=True))
else:
    train(model,
          X_train[:N].to(device),
          Y_color_train[:N].to(device),
          Y_class_train[:N].to(device),
          X_test_dev,
          Y_color_test_dev,
          Y_rgb_test_dev,
          Y_class_test_dev)

rgb_mse, accuracy, final_test_loss = evaluate(model,
                                                    X_test_dev,
                                                    Y_color_test_dev,
                                                    Y_rgb_test_dev,
                                                    Y_class_test_dev)
print(f"Test RGB RMSE: {rgb_mse ** 0.5}")
print(f"Test classification accuracy: {accuracy}")
print(f"Baseline (grayscale) test RGB RMSE: {baseline_rmse}")
print(f"Improvement over baseline: {baseline_rmse - rgb_mse ** 0.5} ({100 * (1 - (rgb_mse ** 0.5) / baseline_rmse):.2f}%)")

# RGB RMSE paired t-test, mean, and standard error

with torch.no_grad():
    model.eval()
    _, test_colors = model(X_test_dev, Y_class_test_dev)
    pred_rgb = outputs_to_rgb(X_test_dev, test_colors).cpu()  # (10000, 64, 48)

model_img_rmse = ((pred_rgb - Y_rgb_test) ** 2).mean(dim=(1, 2)).sqrt().numpy()  # RMSE for each individual image in a vector
baseline_img_rmse = ((baseline_rgb - torch.tensor(test_images)) ** 2).mean(dim=(1, 2, 3)).sqrt().numpy()

n_images = len(model_img_rmse)
model_mean, baseline_mean = model_img_rmse.mean(), baseline_img_rmse.mean()
model_se = model_img_rmse.std(ddof=1) / np.sqrt(n_images)
baseline_se = baseline_img_rmse.std(ddof=1) / np.sqrt(n_images)

diffs = baseline_img_rmse - model_img_rmse
t_stat, p_value = stats.ttest_rel(baseline_img_rmse, model_img_rmse)
diff_mean = diffs.mean()
diff_se = diffs.std(ddof=1) / np.sqrt(n_images)

print(f"Baseline per-image RMSE: mean = {baseline_mean:.6f}, SE = {baseline_se:.6f}")
print(f"Model per-image RMSE: mean = {model_mean:.6f}, SE = {model_se:.6f}")
print(f"Paired t-test (baseline vs. model): t = {t_stat:.4f}, p = {p_value:.3e}, mean difference = {diff_mean:.6f}")

with open(os.path.join(output_dir, f"evaluation_metrics_{TAG}.csv"), mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerow(["num_images", n_images])
    writer.writerow(["baseline_rgb_rmse_mean", baseline_mean])
    writer.writerow(["baseline_rgb_rmse_se", baseline_se])
    writer.writerow(["model_rgb_rmse_mean", model_mean])
    writer.writerow(["model_rgb_rmse_se", model_se])
    writer.writerow(["mean_difference_baseline_minus_model", diff_mean])
    writer.writerow(["mean_difference_se", diff_se])
    writer.writerow(["paired_t_statistic", t_stat])
    writer.writerow(["paired_t_p_value", p_value])
    writer.writerow(["degrees_of_freedom", n_images - 1])


# Plot and save graphs

if not USE_PREV_WEIGHTS:
    torch.save(model.state_dict(), weights_path)  # Save weights

    # Plot test RGB RMSE over time
    with open(os.path.join(output_dir, f"test_rgb_rmse_{TAG}.csv"), mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "test_rgb_rmse", "baseline_rgb_rmse"])
        for epoch, rmse in enumerate(test_rmses):
            writer.writerow([epoch + 1, rmse, baseline_rmse])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(range(1, len(test_rmses) + 1), test_rmses, marker="o", label="TCC")
    ax.axhline(baseline_rmse, color="red", linestyle="--", label="Grayscale baseline")
    ax.set_title(f"Transformer Classifier Colorizer ({TAG})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test RGB RMSE")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"test_rgb_rmse_{TAG}.png"))
    plt.close(fig)

    # Plot training loss vs. test loss
    with open(os.path.join(output_dir, f"train_test_loss_{TAG}.csv"), mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_loss", "test_loss"])
        for epoch, (train_loss, test_loss) in enumerate(zip(train_losses, test_losses)):
            writer.writerow([epoch + 1, train_loss, test_loss])

    fig, ax = plt.subplots(figsize=(12, 6))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, marker="o", label="Training Loss")
    ax.plot(epochs, test_losses, marker="o", label="Test Loss")
    ax.set_title(f"Transformer Classifier Colorizer ({TAG})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"train_test_loss_{TAG}.png"))
    plt.close(fig)

# Plot and save images

num_comparisons = 128

with torch.no_grad():
    for i in range(num_comparisons):
        # Get model output
        grayscale_input = X_test[i:i+1].to(device)
        _, predicted = model(grayscale_input, Y_class_test[i:i+1].to(device))

        # Convert to RGB patches, then rearrange patches into a (32, 32, 3) image
        predicted_patches = outputs_to_rgb(grayscale_input, predicted).cpu()  # (1, 64, 48)
        predicted_image = predicted_patches.reshape(8, 8, 4, 4, 3).permute(0, 2, 1, 3, 4).reshape(32, 32, 3).numpy()

        # Get original color and grayscale image
        original_image = test_images[i]
        grayscale_image = test_lum[i, :, :, 0]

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
