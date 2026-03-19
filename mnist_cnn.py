# Handwritten Digit Classification using MNIST Dataset
# Convolutional Neural Network with data augmentation and regularisation
# Author: Aqsa Gaad
# Style: PEP 8

"""
Handwritten digit classification using a CNN trained on the MNIST dataset.
Demonstrates data augmentation, batch normalisation, dropout regularisation,
and evaluation via confusion matrix.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau


def load_data():
    """Loading MNIST, normalising pixel values, reshaping for CNN, and one-hot encode labels."""
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0
    train_images = train_images.reshape(-1, 28, 28, 1)
    test_images = test_images.reshape(-1, 28, 28, 1)

    train_labels = to_categorical(train_labels, 10)
    test_labels_cat = to_categorical(test_labels, 10)

    return train_images, train_labels, test_images, test_labels, test_labels_cat


def split_and_augment(train_images, train_labels, test_size=0.1, random_state=42):
    """
    Splitting training data into train/validation sets and applying mild augmentation.

    Aggressive augmentation is avoided because digit identity is rotation-sensitive
    (e.g. 6 vs 9). MNIST has 60k samples so augmentation is not strictly required,
    but small shifts and rotations improve robustness to real-world handwriting variation.
    """
    train_aug, val_images, labels_aug, val_labels = train_test_split(
        train_images, train_labels, test_size=test_size, random_state=random_state
    )

    datagen = ImageDataGenerator(
        rotation_range=8,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
    )
    datagen.fit(train_aug)

    return datagen, train_aug, val_images, labels_aug, val_labels


def build_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Building a CNN classifier for greyscale digit images.

    Two conv blocks are sufficient for 28x28 input. BatchNormalization stabilises
    training by reducing internal covariate shift. Dropout(0.5) before the dense
    classifier head is the primary defence against overfitting.
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation="relu"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model(model, datagen, train_aug, labels_aug, val_images, val_labels, epochs=15, batch_size=32):
    """
    Training the model with learning rate reduction on validation loss plateau.

    ReduceLROnPlateau halves the learning rate when val_loss stagnates,
    allowing finer convergence without manual scheduling.
    """
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, verbose=1
    )

    history = model.fit(
        datagen.flow(train_aug, labels_aug, batch_size=batch_size),
        epochs=epochs,
        validation_data=(val_images, val_labels),
        callbacks=[lr_scheduler],
    )

    return history


def plot_training_curves(history):
    """
    Plotting accuracy and loss curves for train and validation sets.

    Divergence between train and val curves is the primary signal for overfitting.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(model, test_images, test_labels):
    """
    Predicting on test set and displaying confusion matrix.

    Reveals which digit pairs the model confuses most (e.g. 4 vs 9, 3 vs 8).
    """
    predictions = model.predict(test_images)
    predicted_labels = np.argmax(predictions, axis=1)

    cm = confusion_matrix(test_labels, predicted_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=range(10), yticklabels=range(10))
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    return predictions


def plot_sample_predictions(test_images, predictions, test_labels):
    """Displaying 5 sample predictions with green/red titles for correct/incorrect."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    for i, ax in enumerate(axes):
        ax.imshow(test_images[i].reshape(28, 28), cmap="gray")
        pred = np.argmax(predictions[i])
        true = test_labels[i]
        color = "green" if pred == true else "red"
        ax.set_title(f"Pred: {pred}\nTrue: {true}", color=color)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def main():
    train_images, train_labels, test_images, test_labels, test_labels_cat = load_data()

    datagen, train_aug, val_images, labels_aug, val_labels = split_and_augment(
        train_images, train_labels
    )

    model = build_model()
    model.summary()

    history = train_model(model, datagen, train_aug, labels_aug, val_images, val_labels)

    test_loss, test_acc = model.evaluate(test_images, test_labels_cat)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}")

    plot_training_curves(history)
    predictions = plot_confusion_matrix(model, test_images, test_labels)
    plot_sample_predictions(test_images, predictions, test_labels)


if __name__ == "__main__":
    main()
