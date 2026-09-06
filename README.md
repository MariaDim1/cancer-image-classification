# Cancer Image Classification using Deep Learning

This project implements a deep learning pipeline for classifying histopathology images using the PathMNIST dataset.

## Overview

The goal of this project is to build a machine learning model capable of identifying patterns in medical images related to cancer research.

## Sample Data

![Test Dataset](results/plots/test_dataset.png)

Sample images from the PathMNIST test dataset, showing the histopathology tissue patches used for classification.

![Test DataLoader](results/plots/test_dataloader.png)

A batch of images as loaded by the PyTorch DataLoader during evaluation.

## Features

- Deep Learning model (CNN) implemented in PyTorch
- Medical image dataset (PathMNIST - MedMNIST)
- Data preprocessing and batching (DataLoader)
- Model training and evaluation pipeline
- Achieved **80.6% test accuracy**

## Tech Stack

- Python
- PyTorch
- NumPy
- Matplotlib

## Project Structure

src/
├── dataset.py
├── dataloader.py
├── model.py
├── train.py
├── evaluate.py


## Results

**Test Accuracy: 80.6%**

![Confusion Matrix](results/plots/confusion_matrix.png)

The confusion matrix shows the model's classification performance across the different tissue classes in the PathMNIST dataset.

![Sample Predictions](results/predictions/predictions.png)

Example predictions from the trained model on unseen test images, showing both correct and incorrect classifications.

## Dataset

MedMNIST (PathMNIST) — [medmnist.com](https://medmnist.com/) · [Zenodo record](https://zenodo.org/records/10519652)

## How to Run

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```
