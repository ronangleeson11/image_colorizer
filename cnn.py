import csv
import os
import pickle
import tarfile
from datetime import datetime

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Model settings

USE_PREV_WEIGHTS = False  # Uses weights from last training session, if available
CONV_CHANNELS = 8
torch.manual_seed(1234)

# Training settings

NUM_EPOCHS = 50
BATCH_SIZE = 128
N = 50000  # Max = 50000
LEARNING_RATE = 0.0001

TAG = f"CNN_{CONV_CHANNELS}_channels_{NUM_EPOCHS}_epochs"  # Appended to output files to prevent overwriting

# Open dataset

with tarfile.open("cifar-100-python.tar.gz", "r:gz") as tar:
    train_file = tar.extractfile("cifar-100-python/train")
    test_file = tar.extractfile("cifar-100-python/test")
    train_data = pickle.load(train_file, encoding="latin1")
    test_data = pickle.load(test_file, encoding="latin1")

# Reshape images

raw_train_images = train_data["data"]  # 50000 (images) x 3072 (pixels)
train_images = raw_train_images.reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1)  # 50000 (images) x 32 (pixels) x 32 (pixels) x 3 (RGB)
raw_test_images = test_data["data"]  # 10000 (images) x 3072 (pixels)
test_images = raw_test_images.reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1)  # 10000 (images) x 32 (pixels) x 32 (pixels) x 3 (RGB)

# Create inputs as grayscale versions of outputs

# Keep RGB values between 0 and 1
Y_train = torch.tensor(train_images, dtype=torch.float32) / 255  # 50000 x 32 x 32 x 3
Y_test = torch.tensor(test_images, dtype=torch.float32) / 255    # 10000 x 32 x 32 x 3
X_train = Y_train.mean(dim=3, keepdim=True)                      # 50000 x 32 x 32 x 1 (grayscale)
X_test = Y_test.mean(dim=3, keepdim=True)                        # 10000 x 32 x 32 x 1 (grayscale)

# Model

class CNN(nn.Module):
    def __init__(self, conv_channels):
        """:param conv_channels: Number of convolution filters in convolution layer"""
        super(CNN, self).__init__()
        self.convolution_layer = nn.Conv2d(1, conv_channels, 3, bias=False, padding=1)
        self.detector_layer = nn.Linear(conv_channels, 3, bias=False)
        self.pooling_layer = nn.MaxPool2d(3, stride=1, padding=1)

    """
    n: Number of examples
    h: Height of image (in pixels)
    w: Width of image (in pixels)
    c: Number of input channels
    """
    def forward(self, x):
        out = torch.einsum("nhwc->nchw", x)  # 50000 x 1 x 32 x 32
        out = self.convolution_layer(out)  # 50000 x 16 x 32 x 32
        out = torch.einsum("nchw->nhwc", out)  # 50000 x 32 x 32 x 16
        out = torch.sigmoid(self.detector_layer(out))  # 50000 x 32 x 32 x 3 (use sigmoid as activation function to keep pixel values between 0 and 1)
        out = torch.einsum("nhwc->nchw", out)  # 50000 x 3 x 32 x 32
        out = self.pooling_layer(out)  # 50000 x 3 x 32 x 32
        return torch.einsum("nchw->nhwc", out)  # 50000 x 32 x 32 x 3


test_rmses = []  # Test RGB RMSE after each epoch
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    colors = model(x)

    rgb_mse = F.mse_loss(colors, y).item()

    return rgb_mse


def train(model, x, y, x_test, y_test):
    """Train the neural model with the given training data"""
    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Construct the optimizer (stochastic gradient descent in this case)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    n = len(dataset)

    for epoch in range(NUM_EPOCHS):
        start = datetime.now()
        model.train()
        loss_total = 0.0

        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            curr_batch_size = xb.size(0)

            colors = model(xb)

            loss = F.mse_loss(colors, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_total += loss.detach().item() * curr_batch_size

        end = datetime.now()

        # Evaluate on the test set after every epoch
        test_rgb_mse = evaluate(model, x_test, y_test)
        test_rmse = test_rgb_mse ** 0.5
        test_rmses.append(test_rmse)

        print(f"Epoch: {epoch + 1}, train loss: {loss_total / n}, test RGB RMSE: {test_rmse}, learning rate: {optimizer.param_groups[0]['lr']}, time: {end - start}s")


model = CNN(CONV_CHANNELS).to(device)

output_dir = f"results_{TAG}"
os.makedirs(output_dir, exist_ok=True)
weights_path = os.path.join(output_dir, f"weights_{TAG}.pt")

X_test_dev = X_test.to(device)
Y_test_dev = Y_test.to(device)

if USE_PREV_WEIGHTS:
    print("Loading previous weights")
    model.load_state_dict(torch.load(weights_path, weights_only=True))
else:
    train(model,
          X_train[:N].to(device),
          Y_train[:N].to(device),
          X_test_dev,
          Y_test_dev)

rgb_mse = evaluate(model, X_test_dev, Y_test_dev)
print(f"Test RGB RMSE: {rgb_mse ** 0.5}")

# Plot and save graphs

if not USE_PREV_WEIGHTS:
    torch.save(model.state_dict(), weights_path)  # Save weights

    # Plot test RGB RMSE over time
    with open(os.path.join(output_dir, f"test_rgb_rmse_{TAG}.csv"), mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "test_rgb_rmse"])
        for epoch, rmse in enumerate(test_rmses):
            writer.writerow([epoch + 1, rmse])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(range(1, len(test_rmses) + 1), test_rmses, marker="o")
    ax.set_title(f"CNN Colorizer ({TAG})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test RGB RMSE")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"test_rgb_rmse_{TAG}.png"))
    plt.close(fig)

# Plot and save images

num_comparisons = 128

with torch.no_grad():
    model.eval()
    for i in range(num_comparisons):
        # Get model output
        grayscale_input = X_test[i:i+1].to(device)
        predicted = model(grayscale_input)  # (1, 32, 32, 3)
        predicted_image = predicted.cpu()[0].numpy()

        # Get original color and grayscale image
        original_image = Y_test[i].numpy()
        grayscale_image = X_test[i, :, :, 0].numpy()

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