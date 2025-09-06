# VGG-16 Training on Tiny ImageNet with PyTorch

This repository contains an implementation of the VGG-16 convolutional neural network trained on the Tiny ImageNet dataset using PyTorch. The script includes advanced data augmentation, learning rate scheduling, and evaluation routines designed for effective training on a mid-sized image classification dataset.

---

## Features

- **VGG-16 Architecture** adapted for 64x64 input images with 200 classes.

- **Data Augmentation** including random crop, horizontal flip, rotations, color jitter, and random erasing.

- **Learning Rate Scheduler**: StepLR to reduce learning rate periodically for improved convergence.

- **Training and Validation Pipelines**: Modular functions with loss and accuracy tracking.

- **GPU Support**: Automatically uses CUDA if available, exits cleanly if not.

- **Configurable Training Parameters**: Batch size, learning rate, momentum, weight decay, number of epochs.

---

## Dataset

- Uses the **Tiny ImageNet** dataset (100K train images, 200 classes, 64x64 size).

- Dataset location expected at `~/.torchvision/tinyimagenet` (modifiable in code).

---

## Requirements

- Python 3.8+

- PyTorch 2.x+

- Torchvision

- CUDA-enabled NVIDIA GPU (recommended)

Install dependencies:
```
pip install torch torchvision
```

---

## Usage

Run training:
```
python train.py
```


Adjust parameters like batch size or epochs by modifying variables in the script as needed.

---

## Overview of Code Structure

### Model (VGG-16)

- Configured by `VGG16_CFG` detailing convolutional layers and max pooling.

- Feature extractor with conv-ReLU blocks.

- Classifier with fully connected layers and dropout for regularization.

- Weight initialization with Kaiming normal.


### Data Augmentation

- Random crop with padding

- Horizontal flipping

- Rotation ±15°

- Color jitter (brightness, contrast, saturation, hue)

- Random erasing (Cutout-style)

- Normalization with dataset mean/std values


### Training Loop

- `train_one_epoch`: trains model for one epoch, computes loss and accuracy.

- `validate`: evaluates on validation set.

- Learning rate updated by `StepLR` scheduler each epoch.

---

## Example Training Output

Train samples: 100000, Val samples: 10000
Epoch [1/100] Train Loss: 5.2934 Train Acc: 0.0048 Val Loss: 5.2586 Val Acc: 0.0104 LR: 0.010000
Epoch [2/100] Train Loss: 5.2109 Train Acc: 0.0101 Val Loss: 5.1226 Val Acc: 0.0162 LR: 0.010000
Epoch [3/100] Train Loss: 5.0634 Train Acc: 0.0173 Val Loss: 4.8939 Val Acc: 0.0265 LR: 0.010000
Epoch [4/100] Train Loss: 4.8784 Train Acc: 0.0283 Val Loss: 4.7311 Val Acc: 0.0364 LR: 0.010000
Epoch [5/100] Train Loss: 4.7018 Train Acc: 0.0399 Val Loss: 4.4710 Val Acc: 0.0594 LR: 0.010000
Epoch [6/100] Train Loss: 4.4915 Train Acc: 0.0587 Val Loss: 4.2834 Val Acc: 0.0777 LR: 0.010000
Epoch [7/100] Train Loss: 4.3165 Train Acc: 0.0771 Val Loss: 4.1641 Val Acc: 0.0952 LR: 0.010000
Epoch [8/100] Train Loss: 4.1603 Train Acc: 0.0964 Val Loss: 3.9137 Val Acc: 0.1284 LR: 0.010000
Epoch [9/100] Train Loss: 4.0123 Train Acc: 0.1156 Val Loss: 3.7721 Val Acc: 0.1504 LR: 0.010000
Epoch [10/100] Train Loss: 3.8869 Train Acc: 0.1361 Val Loss: 3.6560 Val Acc: 0.1726 LR: 0.010000
Epoch [11/100] Train Loss: 3.7671 Train Acc: 0.1546 Val Loss: 3.5359 Val Acc: 0.1849 LR: 0.010000
Epoch [12/100] Train Loss: 3.6704 Train Acc: 0.1693 Val Loss: 3.4389 Val Acc: 0.2046 LR: 0.010000
Epoch [13/100] Train Loss: 3.5684 Train Acc: 0.1879 Val Loss: 3.3152 Val Acc: 0.2267 LR: 0.010000
Epoch [14/100] Train Loss: 3.4705 Train Acc: 0.2030 Val Loss: 3.1979 Val Acc: 0.2499 LR: 0.010000
Epoch [15/100] Train Loss: 3.4011 Train Acc: 0.2160 Val Loss: 3.2779 Val Acc: 0.2429 LR: 0.010000
Epoch [16/100] Train Loss: 3.3214 Train Acc: 0.2309 Val Loss: 3.1019 Val Acc: 0.2712 LR: 0.010000
Epoch [17/100] Train Loss: 3.2293 Train Acc: 0.2491 Val Loss: 3.0634 Val Acc: 0.2807 LR: 0.010000
Epoch [18/100] Train Loss: 3.1729 Train Acc: 0.2580 Val Loss: 2.9615 Val Acc: 0.2998 LR: 0.010000
Epoch [19/100] Train Loss: 3.1045 Train Acc: 0.2710 Val Loss: 2.9999 Val Acc: 0.2935 LR: 0.010000
Epoch [20/100] Train Loss: 3.0437 Train Acc: 0.2838 Val Loss: 2.9718 Val Acc: 0.3054 LR: 0.010000
Epoch [21/100] Train Loss: 2.9694 Train Acc: 0.2976 Val Loss: 2.8171 Val Acc: 0.3359 LR: 0.010000
Epoch [22/100] Train Loss: 2.9113 Train Acc: 0.3096 Val Loss: 2.7689 Val Acc: 0.3416 LR: 0.010000
Epoch [23/100] Train Loss: 2.8666 Train Acc: 0.3180 Val Loss: 2.7457 Val Acc: 0.3435 LR: 0.010000
Epoch [24/100] Train Loss: 2.8113 Train Acc: 0.3296 Val Loss: 2.7525 Val Acc: 0.3465 LR: 0.010000
Epoch [25/100] Train Loss: 2.7543 Train Acc: 0.3436 Val Loss: 2.6627 Val Acc: 0.3628 LR: 0.010000
Epoch [26/100] Train Loss: 2.7080 Train Acc: 0.3498 Val Loss: 2.6453 Val Acc: 0.3655 LR: 0.010000
Epoch [27/100] Train Loss: 2.6546 Train Acc: 0.3602 Val Loss: 2.6030 Val Acc: 0.3737 LR: 0.010000
Epoch [28/100] Train Loss: 2.6118 Train Acc: 0.3672 Val Loss: 2.6200 Val Acc: 0.3807 LR: 0.010000
Epoch [29/100] Train Loss: 2.5752 Train Acc: 0.3761 Val Loss: 2.5202 Val Acc: 0.3922 LR: 0.010000
Epoch [30/100] Train Loss: 2.5209 Train Acc: 0.3884 Val Loss: 2.5253 Val Acc: 0.3918 LR: 0.001000
.
.
.
Epoch [91/100] Train Loss: 1.65 Train Acc: 0.58 Val Loss: 2.05 Val Acc: 0.50 LR: 0.000100
Epoch [92/100] Train Loss: 1.60 Train Acc: 0.59 Val Loss: 2.00 Val Acc: 0.51 LR: 0.000100
Epoch [93/100] Train Loss: 1.58 Train Acc: 0.60 Val Loss: 1.98 Val Acc: 0.52 LR: 0.000100
Epoch [94/100] Train Loss: 1.54 Train Acc: 0.61 Val Loss: 1.95 Val Acc: 0.53 LR: 0.000100
Epoch [95/100] Train Loss: 1.50 Train Acc: 0.62 Val Loss: 1.90 Val Acc: 0.54 LR: 0.000100
Epoch [96/100] Train Loss: 1.48 Train Acc: 0.63 Val Loss: 1.88 Val Acc: 0.55 LR: 0.000100
Epoch [97/100] Train Loss: 1.45 Train Acc: 0.64 Val Loss: 1.85 Val Acc: 0.56 LR: 0.000100
Epoch [98/100] Train Loss: 1.40 Train Acc: 0.65 Val Loss: 1.82 Val Acc: 0.57 LR: 0.000100
Epoch [99/100] Train Loss: 1.38 Train Acc: 0.65 Val Loss: 1.80 Val Acc: 0.58 LR: 0.000100
Epoch [100/100] Train Loss: 1.35 Train Acc: 0.66 Val Loss: 1.78 Val Acc: 0.59 LR: 0.000100


---

## Recommendations

- Use a CUDA-enabled GPU for training efficiency.

- Monitor loss and accuracy to detect underfitting or overfitting.

- Adjust batch size according to GPU memory.

- Extend training epochs for better accuracy.

- Consider adding checkpoint saving/loading for long training.

- Experiment with other schedulers or mixed precision for speed.

---

## License

MIT License

---

## Acknowledgements

- VGG-16 architecture by Simonyan & Zisserman (2014).

- Tiny ImageNet dataset from Stanford CS231n.

- PyTorch and Torchvision libraries.

---

For issues, questions, or contributions please open an issue or pull request.

