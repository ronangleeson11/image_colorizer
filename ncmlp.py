import csv
import os
import pickle
import tarfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # Save plots without opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats


# Model settings

MODEL_NAME = "NCMLP"
torch.manual_seed(1234)

# Training settings

NUM_EPOCHS = 50
BATCH_SIZE = 128
N = 50000            # Max = 50000
TEST_N = 10000         # Max = 10000
LEARNING_RATE = 5e-4
LR_INC = 1.0         # Bold driver
LR_DEC = 1.0
SATURATION_BOOST = 0   # How much more saturation is weighted in loss (0 = regular MSE)
NUM_COMPARISONS = 16

TAG = f"{MODEL_NAME}_ColorFormat.YCC_{SATURATION_BOOST}_sat_boost_{NUM_EPOCHS}_epochs"
if N != 50000 or TEST_N != 10000:
    TAG += f"_train{N}_test{TEST_N}"

output_dir = os.path.join("results", MODEL_NAME, f"results_{TAG}")
# Avoid accidentally overwriting a previous run
if os.path.exists(output_dir):
    raise FileExistsError(f"{output_dir} already exists. Rename it before rerunning.")

# Helper functions

def rgb_to_ycc(rgb):
    """Convert a set of RGB images to YCC. rgb_images: (N, 32, 32, 3) in [0, 1] -> luminance: (N, 32, 32, 1) [0, 1] and chroma: (N, 32, 32, 2) [-0.5, 0.5]"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b  # Converting between RGB and YCC: https://en.wikipedia.org/wiki/YCbCr
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return lum[..., None], np.stack([cb, cr], axis=-1) # N x 32 x 32 x 1


def ycc_to_rgb(lum, chroma):
    """Convert a set of YCC images to RGB. luminance: (..., 1) in [0, 1] and chroma: (..., 2) in [-0.5, 0.5] -> RGB (..., 3) in [0, 1]"""
    cb, cr = chroma[..., 0:1], chroma[..., 1:2]
    r = lum + 1.402 * cr
    g = lum - 0.344136 * cb - 0.714136 * cr
    b = lum + 1.772 * cb
    return torch.cat([r, g, b], dim=-1)


# Open dataset (CIFAR-100 Python archive)

with tarfile.open("cifar-100-python.tar.gz", "r:gz") as tar:
    with tar.extractfile("cifar-100-python/train") as train_file:
        train_data = pickle.load(train_file, encoding="latin1")["data"]
    with tar.extractfile("cifar-100-python/test") as test_file:
        test_data = pickle.load(test_file, encoding="latin1")["data"]

# Create train and test sets (RGB normalized to [0, 1])

train_images = train_data[:N].reshape(N, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
test_images = test_data[:TEST_N].reshape(TEST_N, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
del train_data, test_data

train_lum, train_chroma = rgb_to_ycc(train_images)
test_lum, test_chroma = rgb_to_ycc(test_images)

X_train = torch.from_numpy(train_lum)           # 50000 x 32 x 32 x 1
X_test = torch.from_numpy(test_lum)             # 10000 x 32 x 32 x 1 
Y_color_train = torch.from_numpy(train_chroma)  # 50000 x 32 x 32 x 2
Y_color_test = torch.from_numpy(test_chroma)    # 10000 x 32 x 32 x 2
Y_rgb_test = torch.from_numpy(test_images)      # 10000 x 32 x 32 x 3
del train_images, train_chroma

# Baseline grayscale prediction
baseline_rgb = X_test.expand_as(Y_rgb_test)
baseline_image_mse = ((baseline_rgb - Y_rgb_test) ** 2).mean(dim=(1, 2, 3)).numpy()
baseline_rmse = F.mse_loss(baseline_rgb, Y_rgb_test).item() ** 0.5

# Model

class NeighborColorMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(9, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        n, h, w, _ = x.shape
        # One 3x3 neighborhood per pixel, zero padding at the edges
        neighborhood = F.unfold(x.permute(0, 3, 1, 2), kernel_size=3, padding=1)
        neighborhood = neighborhood.transpose(1, 2)  # B x 1024 x 9
        out = torch.relu(self.fc1(neighborhood))     # B x 1024 x 32
        out = 0.5 * torch.tanh(self.fc2(out))         # Cb and Cr in [-0.5, 0.5]
        return out.reshape(n, h, w, 2)


# saturation-weighted MSE

def loss_parts(pred, target):

    error = ((pred - target) ** 2).mean(dim=-1)
    saturation = target.norm(dim=-1)
    weights = 1 + SATURATION_BOOST * saturation
    return (weights * error).sum(), weights.sum()


def compute_color_loss(pred, target):

    numerator, denominator = loss_parts(pred, target)
    return numerator / denominator


def outputs_to_rgb(true_lum, out):
    # YCbCr conversion, with common scaling of the RGB offsets
    # Scaling preserves the input luma
    delta = ycc_to_rgb(true_lum, out) - true_lum
    low = delta.amin(dim=-1, keepdim=True)
    high = delta.amax(dim=-1, keepdim=True)
    scale = torch.minimum(true_lum / (-low).clamp_min(1e-6),
                          (1 - true_lum) / high.clamp_min(1e-6)).clamp(max=1.0)
    
    return (true_lum + scale * delta).clamp(0, 1)


# Training and evaluation

test_rmses = []
train_losses = []
test_losses = []
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device, flush=True)


@torch.no_grad()
def evaluate(model, test_loader):
    model.eval()
    image_mse = []
    loss_sum = 0.0
    weight_sum = 0.0

    for xb, yb_color, yb_rgb in test_loader:
        xb, yb_color, yb_rgb = xb.to(device), yb_color.to(device), yb_rgb.to(device)
        colors = model(xb)
        rgb = outputs_to_rgb(xb, colors)

        # MSE for each image, averaged over all RGB channel values
        image_mse.append(((rgb - yb_rgb) ** 2).mean(dim=(1, 2, 3)).cpu())
        numerator, denominator = loss_parts(colors, yb_color)
        loss_sum += numerator.item()
        weight_sum += denominator.item()

    image_mse = torch.cat(image_mse).numpy()
    rgb_rmse = float(np.sqrt(image_mse.mean(dtype=np.float64)))
    return rgb_rmse, loss_sum / weight_sum, image_mse


def train(model, train_loader, test_loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    previous_loss = None

    # Write after each epoch so completed epochs survive an interruption
    rmse_path = os.path.join(output_dir, f"test_rgb_rmse_{TAG}.csv")
    loss_path = os.path.join(output_dir, f"train_test_loss_{TAG}.csv")
    with open(rmse_path, "w", newline="") as rf, open(loss_path, "w", newline="") as lf:
        rmse_writer = csv.writer(rf)
        loss_writer = csv.writer(lf)
        rmse_writer.writerow(["epoch", "test_rgb_rmse", "baseline_rgb_rmse"])
        loss_writer.writerow(["epoch", "training_loss", "test_loss"])

        for epoch in range(NUM_EPOCHS):
            start = datetime.now()
            model.train()
            color_total = 0.0

            for xb, yb_color in train_loader:
                xb, yb_color = xb.to(device), yb_color.to(device)
                colors = model(xb)
                loss = compute_color_loss(colors, yb_color)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                color_total += loss.detach().item() * xb.size(0)

            epoch_loss = color_total / len(train_loader.dataset)
            test_rmse, test_loss, image_mse = evaluate(model, test_loader)
            test_rmses.append(test_rmse)
            train_losses.append(epoch_loss)
            test_losses.append(test_loss)
            rmse_writer.writerow([epoch + 1, test_rmse, baseline_rmse])
            loss_writer.writerow([epoch + 1, epoch_loss, test_loss])
            rf.flush()
            lf.flush()

            print(f"Epoch: {epoch + 1}, training loss: {epoch_loss:.6f}, "
                  f"test loss: {test_loss:.6f}, test RGB RMSE: {test_rmse:.6f}, "
                  f"learning rate: {optimizer.param_groups[0]['lr']:.6g}, "
                  f"time: {datetime.now() - start}", flush=True)

            # Bold driver
            if previous_loss is not None:
                optimizer.param_groups[0]["lr"] *= LR_INC if epoch_loss < previous_loss else LR_DEC
            previous_loss = epoch_loss

    return image_mse


# Run training

model = NeighborColorMLP().to(device)
print(f"{MODEL_NAME}: {sum(p.numel() for p in model.parameters())} trainable parameters")
print(f"Training images: {N}, test images: {TEST_N}, epochs: {NUM_EPOCHS}, saturation boost: {SATURATION_BOOST}")

train_loader = DataLoader(TensorDataset(X_train, Y_color_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, Y_color_test, Y_rgb_test), batch_size=BATCH_SIZE, shuffle=False)

os.makedirs(output_dir)
final_image_mse = train(model, train_loader, test_loader)
final_rmse = test_rmses[-1]
print(f"Test RGB RMSE: {final_rmse}")
print(f"Baseline (grayscale) test RGB RMSE: {baseline_rmse}")
print(f"Improvement over baseline: {baseline_rmse - final_rmse}")

# Plot & save graphs for final model and paired-test data

torch.save(model.state_dict(), os.path.join(output_dir, f"weights_{TAG}.pt"))
with open(os.path.join(output_dir, "per_image_mse.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "rgb_mse"])
    for i, error in enumerate(final_image_mse):
        writer.writerow([i, float(error)])

# mean per-image RGB RMSE, SE, and paired t-test

model_img_rmse = np.sqrt(final_image_mse.astype(np.float64))
baseline_img_rmse = np.sqrt(baseline_image_mse.astype(np.float64))
n_images = len(model_img_rmse)
diffs = baseline_img_rmse - model_img_rmse
model_mean, baseline_mean = model_img_rmse.mean(), baseline_img_rmse.mean()
model_se = model_img_rmse.std(ddof=1) / np.sqrt(n_images)
baseline_se = baseline_img_rmse.std(ddof=1) / np.sqrt(n_images)
diff_mean = diffs.mean()
diff_se = diffs.std(ddof=1) / np.sqrt(n_images)
t_stat, p_value = stats.ttest_rel(baseline_img_rmse, model_img_rmse)

print(f"Baseline per-image RMSE: mean = {baseline_mean:.6f}, SE = {baseline_se:.6f}")
print(f"Model per-image RMSE: mean = {model_mean:.6f}, SE = {model_se:.6f}")
print(f"Paired t-test (baseline vs. model): t = {t_stat:.4f}, p = {p_value:.3e}, mean difference = {diff_mean:.6f}")

with open(os.path.join(output_dir, f"evaluation_metrics_{TAG}.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerows([
        ["num_images", n_images],
        ["baseline_rgb_rmse_mean", baseline_mean],
        ["baseline_rgb_rmse_se", baseline_se],
        ["model_rgb_rmse_mean", model_mean],
        ["model_rgb_rmse_se", model_se],
        ["mean_difference_baseline_minus_model", diff_mean],
        ["mean_difference_se", diff_se],
        ["paired_t_statistic", t_stat],
        ["paired_t_p_value", p_value],
        ["degrees_of_freedom", n_images - 1],
    ])

with open(os.path.join(output_dir, "per_image_rmse.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "model_rgb_rmse", "baseline_rgb_rmse"])
    writer.writerows(zip(range(n_images), model_img_rmse, baseline_img_rmse))

# Plot test RGB RMSE over time

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(range(1, NUM_EPOCHS + 1), test_rmses, marker="o", label=MODEL_NAME)
ax.axhline(baseline_rmse, color="red", linestyle="--", label="Grayscale baseline")
ax.set_title(f"{MODEL_NAME} Colorizer ({TAG})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Test RGB RMSE")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"test_rgb_rmse_{TAG}.png"))
plt.close(fig)

# Plot training and test loss

fig, ax = plt.subplots(figsize=(12, 6))
epochs = range(1, NUM_EPOCHS + 1)
ax.plot(epochs, train_losses, marker="o", label="Training Loss")
ax.plot(epochs, test_losses, marker="o", label="Test Loss")
ax.set_title(f"{MODEL_NAME} Colorizer ({TAG})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"train_test_loss_{TAG}.png"))
plt.close(fig)

# Save example colorizations

model.eval()
with torch.no_grad():
    for i in range(min(NUM_COMPARISONS, TEST_N)):
        grayscale_input = X_test[i:i+1].to(device)
        predicted = model(grayscale_input)
        predicted_image = outputs_to_rgb(grayscale_input, predicted).cpu()[0].numpy()

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(test_images[i])
        axes[0].set_title("Original")
        axes[1].imshow(test_lum[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Grayscale Input")
        axes[2].imshow(predicted_image)
        axes[2].set_title("Colorized Output")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"comparison_{i+1}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

print(f"Results saved in {output_dir}")
