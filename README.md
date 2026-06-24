# Waste Classification with Transfer Learning (VGG16)

Capstone project for the IBM TensorFlow Developer course. Trains a binary image classifier to distinguish **organic** vs **recyclable** waste using transfer learning on a pre-trained VGG16 model.

## Approach

Two models are trained and compared:

**1. Feature Extraction** — The VGG16 base is fully frozen. Only the custom dense layers on top are trained. This uses VGG16 purely as a fixed feature extractor.

**2. Fine-Tuning** — The top convolutional block of VGG16 (`block5_conv3` and above) is unfrozen and allowed to update during training. This lets the model adapt low-level features to the specific domain of waste images, improving accuracy.

## Results

| Model | Test Accuracy |
|---|---|
| Feature Extraction | 78% |
| Fine-Tuned | 82% |

Fine-tuning improved accuracy by 4 percentage points on the 200-image test set.

## Dataset

[Waste Classification Data](https://www.kaggle.com/datasets/techsash/waste-classification-data) — 1,200 images split into training and test sets across two classes: Organic (O) and Recyclable (R).

## Stack

- Python 3.12
- TensorFlow 2.17
- Keras (VGG16, ImageDataGenerator)
- scikit-learn (classification report)
- matplotlib

## How to Run

1. Install dependencies:
   ```
   pip install tensorflow==2.17.0 scikit-learn==1.5.1 matplotlib==3.9.2
   ```
2. Run the notebook as a script:
   ```
   jupyter nbconvert --to script waste_classifier.ipynb
   python waste_classifier.py
   ```
   Or run it cell by cell in any Python environment that supports notebooks (VS Code, JupyterLab, Google Colab).
