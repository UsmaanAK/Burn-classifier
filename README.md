# Burn-classifier

A small research/experiment repository that trains convolutional neural networks to classify skin burn images into discrete categories using transfer learning (DenseNet121 and VGG16). This repo contains training scripts, a sample predictions output, and utilities for data-loading, augmentation, training, and evaluation.

## Overview
This project demonstrates a typical transfer-learning pipeline for image classification applied to a skin-burn dataset (local, not included). It contains three training scripts that expect a local dataset arranged into train/valid/test folders with class subdirectories.

Key features
- Transfer learning with DenseNet121 and VGG16 (Keras/TensorFlow)
- Data augmentation using tf.keras.layers preprocessing layers
- Class-weighting for imbalanced classes
- Validation metrics: accuracy, precision, recall, F1 and confusion matrix (computed at runtime)
- Model checkpointing and CSV training logs

## Tech stack
- Python
- TensorFlow / Keras
- NumPy, pandas
- scikit-learn (metrics, class weights)
- Matplotlib, Seaborn

## Project structure
- train_densenet           — DenseNet121 training script (Python source file)
- train_classifier         — VGG16 training script with additional metrics (Python source file)
- train_classifier.py      — simpler VGG16 training script that writes test predictions
- test_predictions.txt     — example output (image filename + predicted class index)

Note: the training scripts are plain text Python files located at repository root. They reference absolute dataset paths by default — update the BASE_PATH/SAVE_PATH constants in the scripts to match your local dataset paths before running.

## Dataset expected structure
The scripts expect a dataset folder with this layout:

<dataset_root>/
  train/
    class_1/
      img001.jpg
      ...
    class_2/
  valid/
    class_1/
    class_2/
  test/
    imgA.jpg
    imgB.jpg

The repository does not include the dataset. The scripts use the variable (in-place) `BASE_PATH` or `base_path` that currently points to a local Desktop path; set this to your dataset root.

## Preprocessing
- Images are resized to 224×224
- Pixel scaling is handled by model-specific preprocess_input (VGG16/DenseNet)
- Data augmentation uses RandomFlip, RandomRotation, RandomZoom, RandomContrast, RandomBrightness layers

## Methodology
- Transfer learning: load ImageNet-pretrained backbone (DenseNet121 or VGG16), freeze most layers, add pooling and dense heads
- Train head for a few epochs, optionally unfreeze last blocks and fine-tune with a reduced learning rate
- Use class weights computed from training labels to address imbalance
- Save best checkpoints and final saved_model directories

## Models / Algorithms
- DenseNet121 (tensorflow.keras.applications.DenseNet121)
- VGG16 (tensorflow.keras.applications.VGG16)
Both use a top classifier head with one softmax output per class.

## Results and evaluation
No committed model performance metrics (accuracy/F1) are included in this repository. The training scripts print and save per-epoch metrics (classification_report, confusion matrix, and CSV training_log) when executed locally. Do not assume any performance numbers without running training locally on your dataset and hardware.

## Installation
1. Create a Python environment (recommended):

   python -m venv .venv
   .\.venv\Scripts\activate

2. Install dependencies:

   pip install -r requirements.txt

Note: Use a machine with a GPU and an appropriate CUDA/cuDNN setup for reasonable training times. TensorFlow will work on CPU but training will be slow.

## Usage
- Edit the dataset and save path constants near the top of each script (BASE_PATH / base_path / SAVE_PATH) to point to your dataset directory and a model output folder.
- Run training (example):

  python train_densenet

  python train_classifier

  python train_classifier.py

On Windows the scripts are plain files containing Python source; invoking `python <path>` works irrespective of filename extension (specify the full path if needed).

Outputs produced when running the scripts (if paths are configured):
- checkpoints (best_model.h5)
- final_saved_model/ (TensorFlow SavedModel)
- training_log.csv
- accuracy.png, loss.png, val_prf.png, confusion_matrix.png
- test_predictions.txt (when using train_classifier.py)

## Example output
An example predictions file (committed): `test_predictions.txt` contains lines of the form `image_filename predicted_class_index`.

## Future improvements
- Add CLI wrappers and config parsing (argparse or YAML) instead of editing files
- Parameterize dataset paths and hyperparameters
- Add automated unit tests and small sample dataset for CI
- Package scripts into a module and add example Jupyter notebooks

## License
This repository is provided under the MIT License. See LICENSE file for details.
