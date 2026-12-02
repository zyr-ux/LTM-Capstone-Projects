# Day 20 Capstone: CIFAR-10 Transfer Learning

## Overview

This project builds and compares two CIFAR-10 image classifiers on a small, class-balanced, offline subset:

- A compact CNN trained from scratch
- A MobileNetV2 transfer-learning model trained in two stages:
  1. Frozen-backbone feature extraction
  2. Fine-tuning of the top 30 backbone layers

The notebook also includes image visualization, data augmentation, early stopping, model checkpointing, learning curves, a confusion matrix, per-class precision and recall, Grad-CAM, and a results-based reflection.

## Files

- `day20_capstone.ipynb`: complete project notebook
- `README.md`: project instructions and run guide
- `day20_best.keras`: created after the notebook finishes training
- `day20_feature_extractor_best.keras`: created during feature-extraction training

## Requirements

Use the hosted JupyterLab environment supplied for the course. The following packages are required:

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn

## Offline prerequisites

The notebook intentionally uses local Keras caches and does not contain download code.

1. CIFAR-10 must already be present under `~/.keras/datasets`.
2. MobileNetV2 ImageNet weights must already be cached by Keras.
3. If either resource is absent and Keras reports a network error, stop and contact the instructor rather than downloading through a proxy.

## How to run

1. Open `day20_capstone.ipynb` in JupyterLab.
2. Choose **Kernel > Restart Kernel and Run All Cells**.
3. Wait for baseline training, feature extraction, and fine-tuning to finish.
4. Confirm that all plots are visible and every code cell completes without an error.
5. In Step 8, read the generated reflection and replace the bracketed Grad-CAM phrase with the observation from your displayed heatmaps.
6. Save the notebook before submission.

CPU training is expected to take several minutes. MobileNetV2 epochs are slower because every 32 x 32 image is resized to 96 x 96.

## Workflow

1. Create balanced subsets with 500 training and 100 test images per class.
2. Visualize 18 labeled samples and verify class counts.
3. Train a three-block baseline CNN with early stopping.
4. Preview horizontal-flip, rotation, and zoom augmentation.
5. Train a frozen MobileNetV2 feature extractor.
6. Fine-tune the upper 30 backbone layers with a learning rate of `1e-5`.
7. Evaluate the final model with accuracy, a confusion matrix, and a classification report.
8. Generate Grad-CAM overlays for correctly classified images.
9. Print a reflection using the run's actual accuracy and confusion-matrix values.

## Expected results

Exact results vary by TensorFlow version and CPU behavior, but typical ranges are:

- Baseline CNN: approximately 0.58 to 0.68 test accuracy
- Frozen feature extractor: approximately 0.75 to 0.85
- Fine-tuned MobileNetV2: approximately 0.80 to 0.88

The expected ordering is usually:

`baseline < feature extraction <= fine-tuning`

A small fine-tuning drop is still a valid result. It can indicate overfitting, too many unfrozen layers, or sensitivity to the learning rate.

## Reflection guidance

The Step 8 reflection is generated from the actual run and includes:

- Baseline, feature-extraction, and fine-tuned accuracy
- Absolute transfer-learning lift over the baseline
- The lowest-recall class
- The most frequent true-class to predicted-class confusion
- A next experiment

The only manual part is the Grad-CAM observation because it must be based on the visible heatmaps. State whether the hot regions overlap the object, the background, or both.

## Notes

- Inputs are stored as `float32` in `[0, 1]`.
- MobileNetV2 preprocessing occurs inside the transfer model.
- Batch normalization layers remain frozen during fine-tuning for stability on the small dataset.
- `EarlyStopping` restores the best validation-accuracy weights.
- The final in-memory best model is saved as `day20_best.keras`.
