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

# Model settings

COLOR_FORMAT = ColorFormat.RGB
USE_PREV_WEIGHTS = False  # Uses weights from last training session, if available
MAX_POOL_ENABLED = False
CONV_CHANNELS = 16
torch.manual_seed(1234)

# Training settings

NUM_EPOCHS = 25
BATCH_SIZE = 128
N = 50000              # Max = 50000
LEARNING_RATE = 5e-4
LR_INC = 1.05          # Bold driver
LR_DEC = 0.5
SATURATION_BOOST = 0  # How much more saturation is weighted in loss (0 = regular MSE)

OUT_CHANNELS = 2 if COLOR_FORMAT == ColorFormat.YCC else 3
TAG = f"CNN_{COLOR_FORMAT}_{"POOL" if MAX_POOL_ENABLED else "NO_POOL"}_{CONV_CHANNELS}_channels_{SATURATION_BOOST}_sat_boost_{NUM_EPOCHS}_epochs"  # Appended to output files to prevent overwriting

print(f"Settings:\n- Color format: {COLOR_FORMAT}\n- Conv channels: {CONV_CHANNELS}\n- Saturation boost: {SATURATION_BOOST}")

# Helper functions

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

if COLOR_FORMAT == ColorFormat.YCC:
    train_target = train_chroma  # 50000 x 32 x 32 x 2
    test_target = test_chroma    # 10000 x 32 x 32 x 2
else:
    train_target = train_images  # 50000 x 32 x 32 x 3
    test_target = test_images    # 10000 x 32 x 32 x 3

X_train = torch.tensor(train_lum, dtype=torch.float32)            # 50000 x 32 x 32 x 1
X_test = torch.tensor(test_lum, dtype=torch.float32)              # 10000 x 32 x 32 x 1
Y_color_train = torch.tensor(train_target, dtype=torch.float32)   # 50000 x 32 x 32 x (2 or 3)
Y_color_test = torch.tensor(test_target, dtype=torch.float32)     # 10000 x 32 x 32 x (2 or 3)
Y_rgb_test = torch.tensor(test_images, dtype=torch.float32)       # 10000 x 32 x 32 x 3

# Baseline grayscale prediction
baseline_rgb = X_test.expand(-1, -1, -1, 3)                       # 10000 x 32 x 32 x 3
baseline_rmse = F.mse_loss(baseline_rgb, Y_rgb_test).item() ** 0.5

# Model

class CNN(nn.Module):
    def __init__(self, conv_channels):
        """:param conv_channels: Number of convolution filters in convolution layer"""
        super(CNN, self).__init__()
        self.convolution_layer = nn.Conv2d(1, conv_channels, 3, padding=1)
        self.detector_layer = nn.Linear(conv_channels, OUT_CHANNELS)
        if MAX_POOL_ENABLED: self.pooling_layer = nn.MaxPool2d(3, stride=1, padding=1)

    """
    n: Number of examples
    h: Height of image (in pixels)
    w: Width of image (in pixels)
    c: Number of input channels
    """
    def forward(self, x):
        out = torch.einsum("nhwc->nchw", x)                 # N x 1 x 32 x 32 (luminance)
        out = self.convolution_layer(out)                   # N x conv_channels x 32 x 32
        out = torch.einsum("nchw->nhwc", out)               # N x 32 x 32 x conv_channels
        out = torch.sigmoid(self.detector_layer(out))       # N x 32 x 32 x 3 (RGB) or 2 (CbCr)
        out = torch.einsum("nhwc->nchw", out)               # N x 3/2 x 32 x 32
        if MAX_POOL_ENABLED: out = self.pooling_layer(out)  # N x 3/2 x 32 x 32
        return torch.einsum("nchw->nhwc", out)              # N x 32 x 32 x 3/2


def compute_color_loss(pred, target):
    error = ((pred - target) ** 2).mean(dim=-1)  # MSE per pixel, (B, 32, 32)

    if COLOR_FORMAT == ColorFormat.YCC:
        saturation = target.norm(dim=-1)                                    # Saturation for YCC is the norm of the chroma vector
    else:
        saturation = target.max(dim=-1).values - target.min(dim=-1).values  # Saturation for RGB is difference between brightest and dimmest color

    weights = 1 + SATURATION_BOOST * saturation
    weights = weights / weights.mean()

    return (weights * error).mean()


def outputs_to_rgb(true_lum, out):
    """Converts model output to RGB images. true_luminance (B, 32, 32, 1) and model_output -> RGB images (B, 32, 32, 3)"""
    if COLOR_FORMAT == ColorFormat.YCC:
        out = ycc_to_rgb(true_lum, out)
    return out.clamp(0, 1)


test_rmses = []    # Test RGB RMSE after each epoch
train_losses = []  # Training loss after each epoch
test_losses = []   # Test loss after each epoch
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)


@torch.no_grad()
def evaluate(model, x, y_color, y_rgb):
    model.eval()
    colors = model(x)

    rgb_mse = F.mse_loss(outputs_to_rgb(x, colors), y_rgb).item()  # Print RGB MSE, even for YCC, for comparison
    test_loss = compute_color_loss(colors, y_color).item()

    return rgb_mse, test_loss


def train(model, x, y_color, x_test, y_color_test, y_rgb_test):
    dataset = TensorDataset(x, y_color)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    previous_loss = None
    n = len(dataset)

    for epoch in range(NUM_EPOCHS):
        start = datetime.now()
        model.train()
        color_total = 0.0

        for xb, yb_color in dataloader:
            xb = xb.to(device)
            yb_color = yb_color.to(device)
            curr_batch_size = xb.size(0)

            colors = model(xb)

            loss = compute_color_loss(colors, yb_color)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            color_total += loss.detach().item() * curr_batch_size

        epoch_loss = color_total / n
        end = datetime.now()

        # Evaluate every epoch
        test_rgb_mse, test_loss = evaluate(model, x_test, y_color_test, y_rgb_test)
        test_rmse = test_rgb_mse ** 0.5
        test_rmses.append(test_rmse)
        train_losses.append(epoch_loss)
        test_losses.append(test_loss)

        print(f"Epoch: {epoch + 1}, training loss: {epoch_loss}, test loss: {test_loss}, test RGB RMSE: {test_rmse}, learning rate: {optimizer.param_groups[0]['lr']}, time: {end - start}s")

        # Bold driver
        if previous_loss is not None:
            optimizer.param_groups[0]["lr"] *= LR_INC if epoch_loss < previous_loss else LR_DEC
        previous_loss = epoch_loss


model = CNN(CONV_CHANNELS).to(device)

output_dir = f"results/CNN/results_{TAG}"
os.makedirs(output_dir, exist_ok=True)
weights_path = os.path.join(output_dir, f"weights_{TAG}.pt")

X_test_dev = X_test.to(device)
Y_color_test_dev = Y_color_test.to(device)
Y_rgb_test_dev = Y_rgb_test.to(device)

if USE_PREV_WEIGHTS:
    print("Loading previous weights")
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
else:
    train(model,
          X_train[:N].to(device),
          Y_color_train[:N].to(device),
          X_test_dev,
          Y_color_test_dev,
          Y_rgb_test_dev)

rgb_mse, final_test_loss = evaluate(model,
                                         X_test_dev,
                                         Y_color_test_dev,
                                         Y_rgb_test_dev)
print(f"Test RGB RMSE: {rgb_mse ** 0.5}")
print(f"Baseline (grayscale) test RGB RMSE: {baseline_rmse}")
print(f"Improvement over baseline: {baseline_rmse - rgb_mse ** 0.5} ({100 * (1 - (rgb_mse ** 0.5) / baseline_rmse):.2f}%)")

# RGB RMSE paired t-test, mean, and standard error

with torch.no_grad():
    model.eval()
    pred_rgb = outputs_to_rgb(X_test_dev, model(X_test_dev)).cpu()  # (10000, 32, 32, 3)

model_img_rmse = ((pred_rgb - Y_rgb_test) ** 2).mean(dim=(1, 2, 3)).sqrt().numpy()  # RMSE for each individual image in a vector
baseline_img_rmse = ((baseline_rgb - Y_rgb_test) ** 2).mean(dim=(1, 2, 3)).sqrt().numpy()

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
    ax.plot(range(1, len(test_rmses) + 1), test_rmses, marker="o", label="CNN")
    ax.axhline(baseline_rmse, color="red", linestyle="--", label="Grayscale baseline")
    ax.set_title(f"CNN Colorizer ({TAG})")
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
    ax.set_title(f"CNN Colorizer ({TAG})")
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
        predicted = model(grayscale_input)

        # Convert to RGB image (32, 32, 3)
        predicted_image = outputs_to_rgb(grayscale_input, predicted).cpu()[0].numpy()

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