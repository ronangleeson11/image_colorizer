import pickle
import tarfile
import torch
import torch.nn as nn
import torch.nn.functional as F

# Open dataset
with tarfile.open("cifar-100-python.tar.gz", "r:gz") as tar:
    train_file = tar.extractfile("cifar-100-python/train")
    test_file = tar.extractfile("cifar-100-python/test")
    train_data = pickle.load(train_file, encoding="latin1")
    test_data = pickle.load(test_file, encoding="latin1")

# Patchify input images and one-hot encode class labels
raw_train_images = train_data["data"]  # 50000 (images) x 3072 (pixels)
train_images = raw_train_images.reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1)  # 50000 (images) x 32 (pixels) x 32 (pixels) x 3 (RGB)

train_grayscale = train_images.mean(axis=3)
train_grayscale_patches = train_grayscale.reshape(50000, 8, 4, 8, 4)
train_grayscale_patches = train_grayscale_patches.transpose(0, 1, 3, 2, 4)
train_grayscale_patches = train_grayscale_patches.reshape(50000, 64, 16)

train_colored_patches = train_images.reshape(50000, 8, 4, 8, 12)
train_colored_patches = train_colored_patches.transpose(0, 1, 3, 2, 4)
train_colored_patches = train_colored_patches.reshape(50000, 64,48)

raw_test_images = test_data["data"]  # 10000 (images) x 3072 (pixels)
test_images = raw_test_images.reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1)  # 10000 (images) x 32 (pixels) x 32 (pixels) x 3 (RGB)

test_grayscale = test_images.mean(axis=3)
test_grayscale_patches = test_grayscale.reshape(10000, 8, 4, 8, 4)
test_grayscale_patches = test_grayscale_patches.transpose(0, 1, 3, 2, 4)
test_grayscale_patches = test_grayscale_patches.reshape(10000, 64, 16)

test_colored_patches = test_images.reshape(10000, 8, 4, 8, 12)
test_colored_patches = test_colored_patches.transpose(0, 1, 3, 2, 4)
test_colored_patches = test_colored_patches.reshape(10000, 64,48)

# TODO: Test with both coarse and fine labels and see which is better
raw_train_classes = train_data["coarse_labels"] # 50000 (one class number for each image)
raw_test_classes = test_data["coarse_labels"] # 10000 (one class number for each image)

# Create inputs as grayscale versions of outputs
Y_class_train = F.one_hot(torch.tensor(raw_train_classes), num_classes=20).float()
Y_class_test = F.one_hot(torch.tensor(raw_test_classes), num_classes=20).float()
X_class_train = torch.tensor(train_grayscale_patches, dtype=torch.float32) / 255  # Cleaner to force pixel values between 0 and 1
X_class_test = torch.tensor(test_grayscale_patches, dtype=torch.float32) / 255


class Classifier(nn.Module): # TODO: Remember to prepend CLS token
    def __init__(self):
        pass

    def forward(self):
        pass


Y_color_train = torch.tensor(train_colored_patches, dtype=torch.float32) / 255
Y_color_test = torch.tensor(test_colored_patches, dtype=torch.float32) / 255
X_color_train = X_class_train
X_color_test = X_class_test


class Colorizer(nn.Module): # TODO: Remember to prepend projected class vector
    def __init__(self):
        pass

    def forward(self):
        pass


class ClassifierColorizer(nn.Module):
    def __init__(self):
        pass

    def forward(self):
        pass
