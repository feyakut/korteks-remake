"""Model architectures for KORTEKS Remake."""

from .mnist_cnn import MNISTClassifier, build_mnist_model

__all__ = ["MNISTClassifier", "build_mnist_model"]
