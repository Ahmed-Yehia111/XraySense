# 🫁 PneumoVision
### Pneumonia Classification Using Deep Learning

## 📌 Overview

**XraySense** is a Deep Learning project focused on classifying chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

The project aims to explore and develop image classification models using Computer Vision techniques to distinguish between normal chest X-ray images and those showing signs of pneumonia.

This project is developed for educational and research purposes.

## 🎯 Project Objectives

- Explore and analyze a medical imaging dataset.
- Perform Exploratory Data Analysis (EDA).
- Apply image preprocessing and augmentation techniques.
- Build and train Deep Learning models for image classification.
- Evaluate model performance using appropriate classification metrics.
- Investigate model performance and potential limitations.

## 📂 Dataset

**Dataset Name:** Chest X-Ray Images (Pneumonia)

**Source:** Paul Mooney – Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

### Dataset Information

| Property | Description |
|---|---|
| Total Reported Images | 5,863 |
| Usable Split Images | 5,856 |
| Image Format | JPEG |
| Number of Classes | 2 |
| Task | Binary Image Classification |

### Classes

- `NORMAL`: Chest X-ray images of normal cases.
- `PNEUMONIA`: Chest X-ray images of pneumonia cases.

### Dataset Distribution

| Dataset | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Train | 1,341 | 3,875 | 5,216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

> Note: The dataset reports 5,863 images, while the commonly documented split counts sum to 5,856 usable images.

## 🛠️ Technologies & Tools

*To be updated based on the final implementation.*

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- OpenCV
- PyTorch / TensorFlow
- Scikit-learn
- Jupyter Notebook

## 🔬 Project Workflow

The project will follow these main stages:

1. **Data Understanding:** Explore the dataset structure and image distribution.
2. **Exploratory Data Analysis:** Analyze class distribution and visualize sample images.
3. **Data Preprocessing:** Resize images, normalize pixel values, and prepare the data.
4. **Data Augmentation:** Apply suitable transformations to improve model generalization.
5. **Model Development:** Build and experiment with Deep Learning architectures.
6. **Model Training:** Train models and monitor training and validation performance.
7. **Model Evaluation:** Evaluate results using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
8. **Results & Analysis:** Compare experiments and analyze model limitations.

## 🗂️ Project Structure

```text
XraySense/
│
├── notebooks/
│   └── exploration.ipynb
│
├── data/
│   └── README.md
│
├── src/
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   └── train.py
│
├── models/
│   └── README.md
│
├── results/
│   └── README.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The project structure is preliminary and will be updated as development progresses.*

## 📊 Evaluation Metrics

The models will be evaluated using:

- Accuracy
- Precision
- Recall (Sensitivity)
- F1-Score
- Confusion Matrix
- ROC Curve and AUC

Special attention will be given to Recall and other clinically relevant evaluation metrics.

## 🚧 Current Progress

- [x] Dataset selection.
- [x] Dataset exploration and initial information gathering.
- [ ] Exploratory Data Analysis (EDA).
- [ ] Image preprocessing.
- [ ] Data augmentation.
- [ ] Model development.
- [ ] Model training and optimization.
- [ ] Model evaluation.
- [ ] Results visualization and analysis.

## 🌐 Local Demo

The project includes a small browser interface in `web/index.html` and a PyTorch prediction server in `app.py`. The page lets you select one of the three saved models, upload an X-ray, and view the predicted class and model scores.

From the project folder, install the app dependencies and start the server:

```bash
pip install -r requirements-app.txt
python app.py
```

Then open http://127.0.0.1:5000. The server expects the three `.pth` weight files in `models/`.

The HTML file contains its CSS and JavaScript. A Python server is still required because browsers cannot load these PyTorch `.pth` weights directly.

## ⚠️ Disclaimer

PneumoVision is an educational and research project, not a medical diagnostic system.

Its predictions should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## 👨‍💻 Author

**Ahmed Yehia**

- GitHub: [Ahmed-Yehia111](https://github.com/Ahmed-Yehia111)

---

⭐ If you find this project interesting, feel free to explore the repository and follow its development.
