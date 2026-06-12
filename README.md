# tensorflow-100-days-10-multiclass-fashion-mnist

This repository implements a Multi-Class Classification neural network in TensorFlow 2 to classify clothing images from the Fashion MNIST dataset into 10 categories. It is Project 10 of a 100-day TensorFlow coding challenge.

## Description
Fashion MNIST is a dataset of Zalando's article images, consisting of a training set of 60,000 examples and a test set of 10,000 examples. Each example is a $28 \times 28$ grayscale image, associated with a label from 10 classes.

This project trains a Multilayer Perceptron (MLP) on the normalized pixel intensities. The network uses Early Stopping to monitor the validation loss and prevent overfitting, restoring the best weights once training stabilizes.

## Model Architecture
- **Input Layer**: Flattening layer ($28 \times 28 \to 784$ input units)
- **Hidden Layer 1**: Dense layer (128 nodes, ReLU activation)
- **Hidden Layer 2**: Dense layer (64 nodes, ReLU activation)
- **Output Layer**: Dense layer (10 nodes, Softmax activation)
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Sparse Categorical Crossentropy

## How to Run
1. Ensure TensorFlow 2 and Matplotlib are installed:
   ```bash
   pip install tensorflow matplotlib numpy
   ```
2. Execute the training script:
   ```bash
   python main.py
   ```

## Results and Visualizations
Upon completion, the script saves a visualization `fashion_mnist_results.png` which shows:
1. **Loss Curves**: The training and validation loss curves over epochs.
2. **Accuracy Curves**: The training and validation accuracy curves.
3. **Sample Test Predictions**: A gallery of test images labeled with predicted (P) and true (T) classes, color-coded (green for correct predictions, red for incorrect).

![Fashion MNIST Results](fashion_mnist_results.png)

## Tags
`tensorflow2` `fashion-mnist` `multiclass-classification` `computer-vision` `keras` `early-stopping` `100-days-of-code` `python`
