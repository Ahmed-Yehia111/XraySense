# XraySense

### Chest X-ray Pneumonia Classification

XraySense is an educational deep-learning project that classifies chest X-ray images into two classes: **NORMAL** and **PNEUMONIA**. It includes a Google Colab exploration/training notebook, saved PyTorch model weights, and a local web demo for running predictions.

> **Medical disclaimer:** This project is for educational and research use only. It is not a medical device and must not be used to diagnose, treat, or rule out disease. Always consult a qualified healthcare professional.

## Project contents

```text
XraySense/
├── app.py
├── requirements-app.txt
├── models/
│   ├── best_cnn_weights.pth
│   ├── densenet121_best_weights.pth
│   └── efficientnet_b0_best_weights.pth
├── notebooks/
│   └── Exploration.ipynb
├── test/                   # Small local demo images
└── web/
    └── index.html
```

## Dataset

The notebook uses the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney on Kaggle. The dataset contains JPEG chest X-rays labeled `NORMAL` or `PNEUMONIA`.

The notebook reports the following original split counts:

| Original split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

The notebook combines the original training and validation folders, then creates a stratified 90/10 train/validation split (`random_state=42`): 4,708 training images and 524 validation images. The original 624-image test split is kept separate for final evaluation. This dataset is imbalanced, particularly in the training data.

## Approach

The notebook, [`notebooks/Exploration.ipynb`](notebooks/Exploration.ipynb), covers dataset inspection, preprocessing, augmentation, model training, and evaluation:

1. Loads images as grayscale and resizes them to 300 × 300 pixels.
2. Scales pixel values to `[0, 1]`.
3. Augments each training image with a randomly rotated (up to 8 degrees) and brightness/contrast-adjusted version. The original and augmented images are both used for training.
4. Trains and evaluates three binary classifiers:
   - **CNN** — a custom convolutional network trained from scratch.
   - **DenseNet-121** — ImageNet-initialized torchvision model fine-tuned for the two classes.
   - **EfficientNet-B0** — ImageNet-initialized torchvision model fine-tuned for the two classes.
5. Selects checkpoints based on validation loss with early stopping, then reports classification metrics and ROC-AUC on the held-out test split.

For DenseNet-121 and EfficientNet-B0, the grayscale image is repeated across three channels, resized to 224 × 224, and normalized with ImageNet mean and standard deviation.

## Test results

The following are the recorded outputs in the notebook, evaluated on the same 624-image test split. Values are rounded as shown in the notebook.

| Model | Accuracy | NORMAL precision | NORMAL recall | NORMAL F1 | PNEUMONIA precision | PNEUMONIA recall | PNEUMONIA F1 | Macro F1 | Weighted F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 0.77 | 0.98 | 0.39 | 0.56 | 0.73 | 0.99 | 0.84 | 0.70 | 0.74 | 0.9173 |
| DenseNet-121 | **0.83** | 0.99 | 0.55 | 0.71 | 0.79 | 1.00 | **0.88** | **0.79** | **0.82** | **0.9708** |
| EfficientNet-B0 | 0.81 | 1.00 | 0.50 | 0.67 | 0.77 | 1.00 | 0.87 | 0.77 | 0.79 | 0.9131 |

Confusion matrices use **rows = actual class** and **columns = predicted class**, ordered `NORMAL`, `PNEUMONIA`:

| Model | Confusion matrix |
|---|---|
| CNN | `[[91, 143], [2, 388]]` |
| DenseNet-121 | `[[129, 105], [1, 389]]` |
| EfficientNet-B0 | `[[117, 117], [0, 390]]` |

### Interpretation

- DenseNet-121 has the highest test accuracy and ROC-AUC in the recorded results. It correctly identifies 389 of 390 pneumonia images, but classifies 105 of 234 normal images as pneumonia.
- EfficientNet-B0 identifies all 390 pneumonia images in this test set, while producing 117 false positives among normal images.
- The CNN misses 2 pneumonia images and produces 143 false positives among normal images.
- The strong pneumonia recall comes with substantially lower recall for the NORMAL class. Accuracy alone therefore does not describe the models' behavior; review the per-class metrics and confusion matrices.

These are results from one dataset split and one recorded notebook run, not an independent clinical evaluation. They should not be interpreted as evidence of clinical safety or generalization to other hospitals, populations, or imaging equipment. The test set is class-imbalanced, and no confidence intervals or external validation are reported.

## Run the local web demo

The local demo is a Flask app that serves [`web/index.html`](web/index.html) and loads the saved PyTorch weights when a model is selected. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose a model, upload an image, and view the predicted class and class scores. The three weight files must be present in `models/`.

## Notebook requirements

The notebook was developed for Google Colab and uses Google Drive and Kaggle Hub to access the dataset. Running it requires access to the dataset and the notebook's Python dependencies; training the models can require substantial compute and storage. The Flask app dependencies are listed separately in [`requirements-app.txt`](requirements-app.txt).

## Technologies

- Python, PyTorch, torchvision
- OpenCV, NumPy, pandas, Pillow
- scikit-learn, Matplotlib
- Flask

## Author

**Ahmed Yehia** — [GitHub](https://github.com/Ahmed-Yehia111)
