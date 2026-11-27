import pickle
import tarfile
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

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
Y_train = torch.tensor(train_images, dtype=torch.float32) / 255  # Cleaner to force pixel values between 0 and 1
Y_test = torch.tensor(test_images, dtype=torch.float32) / 255
# TODO: compute RSME on the Hue-saturation-value space
X_train = Y_train.mean(dim=3, keepdim=True)  # 50000 x 32 x 32 x 1 (grayscale)
X_test = Y_test.mean(dim=3, keepdim=True)  # 50000 x 32 x 32 x 1 (grayscale)

torch.manual_seed(1234)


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


# TODO: Training data is huge, use batches
def train(xdata, ydata):
    """Train the neural model with the given training data"""

    # Construct the optimizer (stochastic gradient descent in this case)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # Gradient descent
    for epoch in range(num_epochs):
        # Forward pass: Compute predicted y by passing x to the model
        Y_pred = model(xdata)

        # Compute and print loss
        loss = criterion(Y_pred, ydata)
        print(f"Epoch: {epoch}, loss: {loss.item()}")

        # Zero gradients, perform a backward pass, and update the weights
        optimizer.zero_grad()

        # Perform a backward pass (backpropagation)
        loss.backward()

        # Update the parameters
        optimizer.step()

# TODO: use RMSE
criterion = torch.nn.MSELoss()
model = CNN(16)
num_epochs = 1
train(X_train, Y_train)
Y_pred = model(X_test).detach()
print(f"Training loss: {criterion(Y_pred, Y_test).item()}")

# Plot some inputs vs their recolored outputs vs the original images
fig, axes = plt.subplots(3, 3, figsize=(6, 6))

for i in range(3):
    axes[i][0].imshow(X_test[i, :, :, 0], cmap="gray")
    axes[i][1].imshow(Y_pred[i])
    axes[i][2].imshow(Y_test[i])
for ax in axes.ravel():
    ax.axis("off")
axes[0][0].set_title("Input")
axes[0][1].set_title("Recolored")
axes[0][2].set_title("Original")

plt.tight_layout()
plt.show()
