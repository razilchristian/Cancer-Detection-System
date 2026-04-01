# 🔬 Cancer Detection Using Machine Learning & Deep Learning

## Project Structure
```
cancer_detection/
├── cancer_detection_model.py   ← Main ML/DL model code
├── app.py                      ← Flask web application
├── requirements.txt            ← Python dependencies
└── README.md
```

## Quick Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the tabular model (works out of the box)
```bash
python cancer_detection_model.py
```
This will:
- Train Random Forest on Wisconsin Breast Cancer dataset (auto-downloaded)
- Print accuracy, precision, recall, F1, AUC
- Save confusion matrix and ROC curve plots

### 3. Run Flask web app
```bash
python app.py
# Visit http://localhost:5000
```

### 4. For CNN image model — prepare dataset
```
dataset/
  train/
    cancer/       ← cancerous images
    no_cancer/    ← normal images
  val/
    cancer/
    no_cancer/
  test/
    cancer/
    no_cancer/
```

Download from Kaggle:
- Histopathologic Cancer Detection: https://www.kaggle.com/c/histopathologic-cancer-detection
- Breast Cancer Ultrasound Images: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset

Then in `cancer_detection_model.py`, call:
```python
train_data, val_data, test_data = get_data_generators(
    'dataset/train', 'dataset/val', 'dataset/test'
)
tl_model = build_transfer_learning_model("VGG16")
history = train_cnn(tl_model, train_data, val_data)
plot_training_history(history)
evaluate_cnn(tl_model, test_data)
```

## Model Performance (Wisconsin Dataset)
| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~96.5% |
| Precision | ~97.1% |
| Recall    | ~95.9% |
| F1-Score  | ~96.5% |
| ROC-AUC   | ~99.8% |

## Technologies
- **Python 3.10**
- **TensorFlow/Keras** — CNN + Transfer Learning (VGG16, ResNet50, InceptionV3)
- **OpenCV** — Image processing
- **Scikit-learn** — Random Forest, evaluation metrics
- **Flask** — Web deployment
- **NumPy, Pandas, Matplotlib, Seaborn** — Data handling & visualization
