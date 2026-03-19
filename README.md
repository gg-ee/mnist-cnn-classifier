# Handwritten Digit Classification — MNIST CNN

A convolutional neural network built with TensorFlow/Keras to classify 
handwritten digits from the MNIST dataset.

## What it does
- Loads and preprocesses the MNIST dataset (60,000 training images)
- Applies mild data augmentation to improve generalisation
- Trains a two-block CNN with batch normalisation and dropout regularisation
- Evaluates performance with training curves and a confusion matrix

## Model architecture
- Conv2D (32 filters) → BatchNorm → MaxPooling
- Conv2D (64 filters) → BatchNorm → MaxPooling
- Dense (128) → Dropout(0.5) → Softmax output (10 classes)

## Requirements
pip install tensorflow numpy matplotlib seaborn scikit-learn

## Usage
python mnist_cnn.py
