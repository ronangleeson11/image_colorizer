# image_colorizer
Uses four neural network architectures (CNN, TCC, RGBMLP, NCMLP) to colorize grayscale images from the CIFAR-100 dataset

Note: Download the dataset at https://cave.cs.toronto.edu/kriz/cifar.html and put it in your local copy of this repository. The dataset is too big for git, so I added it the the .gitignore. Do not extract the archive as all scripts read it directly.

### Training Settings

Training settings can be modified at the top of each Python file. The default settings are:

| Setting | Default value | Description |

| NUM_EPOCHS | 50 | Number of training epochs |  
| BATCH_SIZE | 128 | Number of impages per batch |  
| N | 50000 | Number of training images |  
| TEST_N | 10000 | Number of test images |  
| LEARNING_RATE | 0.0005 | Learning rate for Adam |  
| LR_INC | 1.0 | Learning rate increase factor (bold driver) |  
| LR_DEC | 1.0 | Learning rate decrease factor (bold driver) |  
| SATURATION_BOOST | 0 | Additional weighting of saturated colors in the loss function (see compute_color_loss for formula) |  
| NUM_COMPARISONS | 128 | Number of example colorizations saved |  

All models automatically select CUDA, MPS, or CPU depending on which is available

To reproduce the saturation boost runs, run each model seprately with SATURATION_BOOST set to 0, 8, and 32

### Results

Results are saved in the following directories:
    results/CNN
    results/NCMLP
    results/RGBMLP
    results/TCC

## How to run the mlp models

## Dependencies

All models require Python 3 and the following libraries:
    -PyTorch
    -NumPy
    -Matplotlib
    -SciPy

Dependencies can be installed with the command:
    pip install torch numpy matplotlib scipy

### RGBMLP

The RGBMLP predicts RGB values for each pixel using its grayscale intensity as the input

To train and evaluate the model, run the following command from the root directory of the repository:
    python rgbmlp.py

### NCMLP

The NCMLP predicts Cb and Cr chrominance values using a 3x3 neighborhood of grayscale pixels. The preidicted chrominance is combined with the original luma to reconstruct the RGB image

To trainin and evalute the model, run the following command from the root directory of the repository:
    python ncmlp.py
