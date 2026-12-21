# CNN from scratch on CIFAR-10

A convolutional network built layer by layer in Keras, no pretrained weights, trained on CIFAR-10 to 83.3% test accuracy.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![CIFAR-10](https://img.shields.io/badge/CIFAR--10-10%20classes-8A2BE2)

## Results

| Split | Accuracy | Loss |
|---|---|---|
| Train (50,000) | 92.76% | 0.206 |
| Test (10,000) | **83.31%** | 0.565 |

Training ran the full 30 epochs. The last training epoch reported 88.2% running accuracy; evaluating the finished model on the whole training set gives 92.8% because dropout is off at inference. The nine-point train-test gap is the honest cost of a from-scratch model on 50k images with no augmentation.

## Architecture

Three convolutional blocks, each doubling the channels, then a small classifier head:

| Block | Layers |
|---|---|
| 1 | Conv2D 32 (3x3, same) -> BatchNorm -> ReLU -> Conv2D 32 -> BatchNorm -> ReLU -> MaxPool 2x2 -> Dropout 0.25 |
| 2 | Conv2D 64 -> BatchNorm -> ReLU -> Conv2D 64 -> BatchNorm -> ReLU -> MaxPool 2x2 -> Dropout 0.25 |
| 3 | Conv2D 128 -> BatchNorm -> ReLU -> Conv2D 128 -> BatchNorm -> ReLU -> MaxPool 2x2 -> Dropout 0.25 |
| Head | Flatten -> Dense 128 -> ReLU -> Dropout 0.5 -> Dense 10 -> Softmax |

Compiled with Adam and `sparse_categorical_crossentropy` on 0-1 scaled inputs (`xtrain/255.0`), 30 epochs.

Two choices carry the result. **BatchNorm after every convolution** keeps the deeper blocks trainable without careful initialisation, and **dropout at three depths** (0.25 inside the blocks, 0.5 before the output) holds the train-test gap to single digits.

## What the notebook does

1. Load CIFAR-10 through `keras.datasets` and confirm shapes: `(50000, 32, 32, 3)` and `(10000, 32, 32, 3)`.
2. Reshape labels from `(n, 1)` to `(n,)` for sparse categorical loss.
3. Plot sample images with their class names to check the data is what it claims.
4. Scale pixels to 0-1.
5. Build, compile and print the model summary.
6. Fit for 30 epochs and save to `Images Classification.h5`.
7. Evaluate on train and test, then plot the confusion matrix and print the classification report.

## Run it

```bash
git clone https://github.com/mostafa-3bdelaal/Train-CNN.git
cd Train-CNN
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Learn_CNN.ipynb
```

A GPU makes this comfortable; on CPU the 30 epochs take hours. CIFAR-10 downloads itself through Keras.

## Limitations

- **No augmentation.** Random crops and flips are the cheapest few points on CIFAR-10 and are missing here.
- **No validation split.** Epochs are fixed at 30, so there is no early stopping, and the test set was looked at while iterating.
- **No pretrained backbone.** A ResNet or VGG16 with frozen ImageNet weights beats 83% on far less compute; this notebook is about building the layers by hand.
- The saved `.h5` is not in the repo, so the notebook has to be re-run to reproduce the weights.

## Author

Mostafa Ahmed, AI engineer.
