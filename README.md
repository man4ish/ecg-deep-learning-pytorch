# ECG Deep Learning with PyTorch

A simple deep learning project demonstrating **12-lead ECG signal classification** using a 1D Convolutional Neural Network (CNN) implemented in PyTorch.

## Overview

This project demonstrates an end-to-end workflow for ECG signal classification, including:

- Synthetic ECG signal generation
- 1D CNN model development
- Model training and validation
- Performance evaluation
- ECG signal visualization

## Model Architecture

The CNN consists of:

- Three 1D convolutional layers
- Batch normalization and ReLU activation
- Max pooling
- Adaptive average pooling
- Fully connected classification layer

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn


Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python ecg_cnn_classification.py
```

## Dataset

This project uses synthetically generated 12-lead ECG signals for demonstration and experimentation.
