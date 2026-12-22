# Animal Image Classification Using CNN

## Project Overview

This project builds a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify animal images into **10 different categories**.

The notebook extracts and prepares the image dataset, changes the original Italian folder names into English, loads and cleans the images, examines class distribution, calculates class weights, applies data augmentation, builds a CNN, and trains the model.

## Dataset

The notebook uses an animal image dataset stored in a ZIP file in Google Drive. The archive is extracted into a folder named:

```text
raw-img/
```

The notebook renames the original Italian class folders into English:

| Original folder name | English class |
|---|---|
| cane | dog |
| cavallo | horse |
| elefante | elephant |
| farfalla | butterfly |
| gallina | chicken |
| gatto | cat |
| mucca | cow |
| pecora | sheep |
| ragno | spider |
| scoiattolo | squirrel |

Dataset information recorded in the notebook:

- Total images: **26,179**
- Training images: **20,944**
- Validation images: **5,235**
- Number of classes: **10**
- Image size: **128 × 128**
- Batch size: **32**

## Technologies and Libraries

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Seaborn
- Pillow (PIL)
- Scikit-learn

## Installation

Install the required packages:

```bash
pip install tensorflow numpy matplotlib seaborn pillow scikit-learn
```

## Project Workflow

1. **Import libraries** – Imports TensorFlow/Keras, NumPy, Matplotlib, and Seaborn. Random seeds are set to `42`.
2. **Extract the dataset** – Extracts the animal dataset ZIP file from the Google Drive path specified in the notebook.
3. **Rename class folders** – Converts the 10 Italian folder names into English names.
4. **Load the dataset** – Uses `image_dataset_from_directory()` to create training and validation datasets with an 80/20 split.
5. **Normalize images** – Rescales image pixel values from `0–255` to `0–1`.
6. **Clean image files** – Checks image files with Pillow and removes files that cannot be verified as valid images. The recorded output reports that no corrupted files were removed.
7. **Visualize sample images** – Displays sample images with their class labels.
8. **Analyze class distribution** – Counts the images in each class and calculates each class's percentage of the full dataset.
9. **Calculate class weights** – Uses Scikit-learn's `compute_class_weight()` to calculate balanced weights for the 10 classes.
10. **Apply data augmentation** – Uses random horizontal flipping, rotation, zoom, contrast adjustment, and translation.
11. **Configure callbacks** – Sets up early stopping, model checkpointing, and learning-rate reduction.
12. **Build the CNN** – Creates convolutional and dense layers with batch normalization, global average pooling, and dropout.
13. **Compile the model** – Uses Adam, sparse categorical cross-entropy, and accuracy.
14. **Train the model** – Trains for up to 100 epochs and passes the calculated class weights to the training process.

## Model Architecture

The Sequential CNN includes:

- Input layer: `128 × 128 × 3`
- Data augmentation
- Convolutional layers with 32, 64, 128, and 256 filters
- Batch normalization and max pooling
- Global average pooling
- Dense layer with 256 units
- Dropout with a rate of 0.4
- Dense layer with 128 units
- Dropout with a rate of 0.3
- 10-unit softmax output layer

## User Feedback and Prediction Correction

The project also includes a user-guided correction option for cases where the model does not recognize an uploaded animal image correctly.

If the model predicts the wrong animal, the user can provide the correct animal name through the correction option shown below the prediction. This allows the user to identify what the image actually contains and report the model's mistake.

The intended correction workflow is:

1. The user uploads an animal image.
2. The model predicts one of the 10 supported animal classes.
3. If the prediction is incorrect, the user selects or enters the correct animal class using the correction option.
4. The corrected label can be collected as feedback for improving the classifier.
5. Once corrected examples are added to the training data and the model is retrained, the model can learn from those examples and improve future predictions.

**Important:** The uploaded `Animal.ipynb` notebook contains the CNN training workflow, but it does not show the user-interface code or the feedback-saving/retraining implementation. This section documents the application feature as described by the project author. A correction entered by a user does not automatically update a trained neural network unless the application saves that corrected example and uses it in a retraining or model-update process.

## Class Imbalance Handling

The notebook calculates balanced class weights using the number of images in each class. These weights are passed to `model.fit()` through the `class_weight` argument so that classes with fewer images can receive greater weight during training.

## Training Configuration

| Setting | Value |
|---|---|
| Image size | 128 × 128 |
| Batch size | 32 |
| Maximum epochs | 100 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Validation split | 20% |
| Class weighting | Balanced class weights |

Training callbacks:

- **EarlyStopping:** monitors validation loss, uses a patience of 10, and restores the best weights.
- **ModelCheckpoint:** saves the model when validation accuracy improves.
- **ReduceLROnPlateau:** reduces the learning rate when validation loss stops improving.

## Training Result

The recorded training log includes a validation accuracy of **75.00%** at epoch 34. This is a value observed in the training log; the notebook does not include a separate final test-set evaluation or a classification report.

## How to Run

1. Open `Animal.ipynb` in Google Colab or Jupyter Notebook.
2. Install the required libraries.
3. Place the animal dataset ZIP file in the Google Drive location specified in the notebook.
4. Run the extraction cell to create the `raw-img` directory.
5. Run the notebook cells in order so the folder renaming, dataset loading, preprocessing, class-weight calculation, model creation, and training steps are completed.
6. Update the dataset and model paths if you are using a different environment.

## Notes

- The notebook uses Google Colab and Google Drive paths. Change these paths when running outside Colab.
- The class-folder renaming step expects the original Italian folder names.
- The notebook's sample visualization heading says “Flower Dataset Samples,” but the dataset itself contains animal images.
- The notebook does not show a separate test-set evaluation or classification report.

## Author
Muhammad Sohail
