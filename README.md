# Cancer Image Classification using Deep Learning

This project implements a deep learning pipeline for classifying histopathology images using the PathMNIST dataset.

## Overview

The goal of this project is to build a machine learning model capable of identifying patterns in medical images related to cancer research.

## Features

* Deep Learning model (CNN) implemented in PyTorch
* Medical image dataset (PathMNIST - MedMNIST)
* Data preprocessing and batching (DataLoader)
* Model training and evaluation pipeline
* Achieved **80.6% test accuracy**

## Tech Stack

* Python
* PyTorch
* NumPy
* Matplotlib

## Project Structure

```
src/
 ├── dataset.py
 ├── dataloader.py
 ├── model.py
 ├── train.py
 ├── evaluate.py
```

## Results

* Test Accuracy: **80.6%**
* Confusion Matrix (see results/plots)
* Sample Predictions (see results/plots)

## Dataset

MedMNIST (PathMNIST)
https://medmnist.com/
https://zenodo.org/records/10519652

## How to Run

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```

## Author

Maria Dimou
