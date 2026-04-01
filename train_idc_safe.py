"""
train_idc_safe.py - Train CNN on REAL IDC dataset with CLASS BALANCING
Improved version for better accuracy (target 85-90%)
"""

import numpy as np
import os
import cv2
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================================
# CONFIGURATION
# ============================================================

# Your dataset path
DATASET_PATH = r"C:\Users\riyac\Downloads\archive"

# Training settings
BATCH_SIZE = 32
EPOCHS = 30  # Increased for better learning
IMG_SIZE = 96

# Model selection: 'mobilenet' (faster) or 'resnet50' (better accuracy)
MODEL_TYPE = 'mobilenet'  # Change to 'resnet50' for better accuracy (slower)

# Use data augmentation
USE_AUGMENTATION = True

# Use all benign images? (True = use all 3476, False = balance with cancer)
USE_ALL_BENIGN = False  # Set to True to use all benign images

# ============================================================
# STEP 1: LOAD ALL IMAGES
# ============================================================

print("=" * 60)
print("🚀 IMPROVED TRAINING - REAL IDC Dataset")
print("=" * 60)

# Check if dataset exists
if not os.path.exists(DATASET_PATH):
    print(f"\n❌ ERROR: Dataset not found at: {DATASET_PATH}")
    exit()

print("\n📁 Loading ALL images with REAL labels...")

# Find ALL images
cancer_images = glob(os.path.join(DATASET_PATH, '*', '1', '*.png'))
benign_images = glob(os.path.join(DATASET_PATH, '*', '0', '*.png'))

print(f"\n   Found {len(cancer_images)} Malignant images")
print(f"   Found {len(benign_images)} Benign images")

# ============================================================
# STEP 2: BALANCE THE CLASSES
# ============================================================

if USE_ALL_BENIGN:
    # Use ALL benign images (3,476) but balance with oversampling cancer
    print(f"\n⚖️ Using ALL {len(benign_images)} Benign images")
    print(f"   Will oversample Malignant images to match")
    n_cancer = len(cancer_images)
    n_benign = len(benign_images)
    
    # We'll use all benign, and duplicate cancer images to match
    import copy
    cancer_images_balanced = copy.deepcopy(cancer_images)
    # Duplicate cancer images to match benign count
    while len(cancer_images_balanced) < n_benign:
        cancer_images_balanced.extend(cancer_images[:min(len(cancer_images), n_benign - len(cancer_images_balanced))])
    
    cancer_images = cancer_images_balanced
    benign_images = benign_images
    
    print(f"   After balancing: {len(cancer_images)} Malignant, {len(benign_images)} Benign")
else:
    # Use ALL cancer images and equal number of benign (balanced)
    n_cancer = len(cancer_images)
    n_benign = min(n_cancer, len(benign_images))
    
    print(f"\n⚖️ Balancing classes...")
    print(f"   Using ALL {n_cancer} Malignant images")
    print(f"   Using {n_benign} Benign images (random sample)")
    
    # Randomly sample benign images
    np.random.seed(42)
    benign_images = np.random.choice(benign_images, n_benign, replace=False).tolist()

# ============================================================
# STEP 3: LOAD IMAGES WITH PROGRESS BAR
# ============================================================

images = []
labels = []

print("\n🖼️ Loading Malignant images...")
total_cancer = len(cancer_images)
for i, img_path in enumerate(cancer_images):
    if i % 200 == 0 and i > 0:
        print(f"   Loaded {i}/{total_cancer} Malignant images")
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        images.append(img)
        labels.append(1)  # 1 = Malignant
    except Exception as e:
        print(f"   Warning: Could not load {img_path}: {e}")

print("\n🖼️ Loading Benign images...")
total_benign = len(benign_images)
for i, img_path in enumerate(benign_images):
    if i % 200 == 0 and i > 0:
        print(f"   Loaded {i}/{total_benign} Benign images")
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        images.append(img)
        labels.append(0)  # 0 = Benign
    except Exception as e:
        print(f"   Warning: Could not load {img_path}: {e}")

X = np.array(images, dtype=np.float32)
y = np.array(labels)

print(f"\n✅ Loaded {len(X)} images!")
print(f"   Malignant (Cancer): {(y == 1).sum()}")
print(f"   Benign (No Cancer): {(y == 0).sum()}")

# ============================================================
# STEP 4: SPLIT DATA
# ============================================================

print("\n📊 Splitting data...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training: {len(X_train)} images")
print(f"   Validation: {len(X_val)} images")

# ============================================================
# STEP 5: COMPUTE CLASS WEIGHTS
# ============================================================

print("\n⚖️ Computing class weights...")
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"   Class 0 (Benign) weight: {class_weights[0]:.2f}")
print(f"   Class 1 (Malignant) weight: {class_weights[1]:.2f}")

# ============================================================
# STEP 6: DATA AUGMENTATION (IMPROVED)
# ============================================================

print("\n🔄 Setting up data augmentation...")

if USE_AUGMENTATION:
    train_datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
else:
    train_datagen = ImageDataGenerator()

val_datagen = ImageDataGenerator()

# ============================================================
# STEP 7: BUILD MODEL (WITH OPTION TO USE RESNET50)
# ============================================================

print(f"\n🔧 Building model: {MODEL_TYPE.upper()}...")

if MODEL_TYPE == 'resnet50':
    # ResNet50 - better accuracy but slower
    from tensorflow.keras.applications import ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
else:
    # MobileNetV2 - faster, good accuracy
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

# Unfreeze the last 30 layers for fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model = keras.Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(1024, activation='relu'),  # Larger dense layer
    BatchNormalization(),
    Dropout(0.5),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

# Use lower learning rate for fine-tuning
optimizer = Adam(learning_rate=0.00001)

# FIXED: Removed F1Score metric (not supported in this version)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=[
        'accuracy', 
        keras.metrics.AUC(name='auc'), 
        keras.metrics.Precision(name='precision'), 
        keras.metrics.Recall(name='recall')
    ]
)

model.summary()

# ============================================================
# STEP 8: TRAIN WITH IMPROVED CALLBACKS
# ============================================================

print("\n🏋️ Training with improved settings...")
print(f"   This will take about 20-30 minutes...")

callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        verbose=1,
        min_lr=1e-7
    ),
    ModelCheckpoint(
        'best_idc_model_balanced.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    ),
    CSVLogger('training_log.csv', append=True)
]

history = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE, shuffle=True),
    validation_data=val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE, shuffle=False),
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# STEP 9: SAVE MODEL
# ============================================================

model.save('cancer_detection_cnn_balanced.h5')
print("\n💾 Model saved: cancer_detection_cnn_balanced.h5")

# ============================================================
# STEP 10: EVALUATE
# ============================================================

print("\n📊 Evaluating model...")
results = model.evaluate(X_val, y_val, verbose=0)
metric_names = ['loss', 'accuracy', 'auc', 'precision', 'recall']

print(f"\n✅ Final Performance on Validation Set:")
for name, value in zip(metric_names, results):
    if name == 'loss':
        print(f"   {name.capitalize()}: {value:.4f}")
    else:
        print(f"   {name.capitalize()}: {value*100:.2f}%")

# ============================================================
# STEP 11: PLOT TRAINING HISTORY
# ============================================================

print("\n📈 Plotting training history...")
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(history.history['auc'], label='Train AUC', linewidth=2)
plt.plot(history.history['val_auc'], label='Validation AUC', linewidth=2)
plt.title('ROC-AUC Score')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_improved.png', dpi=150)
plt.show()

print("\n📊 Training history saved: training_history_improved.png")

# ============================================================
# STEP 12: CONFUSION MATRIX
# ============================================================

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

print("\n📊 Generating Confusion Matrix...")
y_pred_proba = model.predict(X_val, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_improved.png', dpi=150)
plt.show()

print("\n📊 Classification Report:")
print(classification_report(y_val, y_pred, target_names=['Benign', 'Malignant']))

# ============================================================
# STEP 13: QUICK TEST ON SAMPLE IMAGES
# ============================================================

print("\n🔮 Testing on random samples...")

print("\n   Testing on MALIGNANT images:")
# Get sample malignant images
sample_cancer = [img for img in cancer_images if '1' in img][:3]
for i, img_path in enumerate(sample_cancer):
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img_batch = np.expand_dims(img, axis=0)
        pred = model.predict(img_batch, verbose=0)[0][0]
        print(f"      Image {i+1}: Actual Malignant → Prediction: {'Malignant' if pred > 0.5 else 'Benign'} ({pred*100:.1f}%)")

print("\n   Testing on BENIGN images:")
# Get sample benign images
sample_benign = [img for img in benign_images if '0' in img][:3]
for i, img_path in enumerate(sample_benign):
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img_batch = np.expand_dims(img, axis=0)
        pred = model.predict(img_batch, verbose=0)[0][0]
        print(f"      Image {i+1}: Actual Benign → Prediction: {'Malignant' if pred > 0.5 else 'Benign'} ({pred*100:.1f}%)")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("🎉 IMPROVED TRAINING COMPLETE!")
print("=" * 60)
print(f"\n📊 Final Model Performance:")
for name, value in zip(metric_names, results):
    if name == 'loss':
        print(f"   {name.capitalize()}: {value:.4f}")
    else:
        print(f"   {name.capitalize()}: {value*100:.2f}%")
print(f"\n💾 Model saved as: cancer_detection_cnn_balanced.h5")
print(f"📈 Training plot saved as: training_history_improved.png")
print(f"📊 Confusion matrix saved as: confusion_matrix_improved.png")
print(f"\n🚀 Next steps:")
print(f"   1. Restart your Flask app: python app.py")
print(f"   2. Test with BOTH cancer and benign images from your dataset!")
print("=" * 60)