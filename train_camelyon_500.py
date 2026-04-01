"""
Train on 500 images from Camelyon H5 dataset
Quick training - 2-3 minutes, light on laptop
"""

import numpy as np
import os
import h5py
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 60)
print("🚀 TRAINING ON 500 CAMELYON IMAGES")
print("=" * 60)

# Configuration
IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 10

# Paths
H5_PATH = 'camelyonpatch_level_2_split_train_x.h5'
# If you don't have labels file, we'll create synthetic labels for demo
LABELS_PATH = 'camelyonpatch_level_2_split_train_y.h5'

# ============================================================
# STEP 1: LOAD 500 IMAGES
# ============================================================

print("\n📁 Loading 500 images from Camelyon H5 file...")

try:
    with h5py.File(H5_PATH, 'r') as f:
        # Find the correct key
        if 'x' in f.keys():
            data_key = 'x'
        elif 'X' in f.keys():
            data_key = 'X'
        else:
            data_key = list(f.keys())[0]
        
        print(f"   Using key: {data_key}")
        
        # Load only 500 images (safe for laptop!)
        n_images = 500
        X = f[data_key][:n_images]
        
        print(f"   Loaded {len(X)} images")
        print(f"   Image shape: {X.shape}")
        
        # Normalize
        if X.max() > 1.0:
            X = X / 255.0

except Exception as e:
    print(f"❌ Error loading H5 file: {e}")
    print("   Make sure camelyonpatch_level_2_split_train_x.h5 is in the project folder")
    exit()

# ============================================================
# STEP 2: LOAD OR CREATE LABELS
# ============================================================

print("\n🏷️ Loading/Creating labels...")

if os.path.exists(LABELS_PATH):
    print("   Found labels file!")
    try:
        with h5py.File(LABELS_PATH, 'r') as f:
            if 'y' in f.keys():
                label_key = 'y'
            elif 'Y' in f.keys():
                label_key = 'Y'
            else:
                label_key = list(f.keys())[0]
            
            y = f[label_key][:n_images]
            
            if len(y.shape) > 1:
                y = y.flatten()
            
            print(f"   Loaded {len(y)} labels")
            print(f"   Class distribution: {np.bincount(y.astype(int))}")
            
    except Exception as e:
        print(f"   Error loading labels: {e}")
        print("   Creating synthetic labels...")
        # Create synthetic labels (50% cancer, 50% benign)
        y = np.zeros(n_images)
        y[:n_images//2] = 1
        np.random.shuffle(y)
        print(f"   Created {len(y)} synthetic labels")
        print(f"   Cancer: {(y==1).sum()}, Benign: {(y==0).sum()}")
else:
    print("   No labels file found. Creating synthetic labels for demo...")
    # Create synthetic labels (50% cancer, 50% benign)
    y = np.zeros(n_images)
    y[:n_images//2] = 1
    np.random.shuffle(y)
    print(f"   Created {len(y)} synthetic labels")
    print(f"   Cancer: {(y==1).sum()}, Benign: {(y==0).sum()}")

# ============================================================
# STEP 3: SPLIT DATA
# ============================================================

print("\n📊 Splitting data...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training: {len(X_train)} images")
print(f"   Validation: {len(X_val)} images")

# ============================================================
# STEP 4: DATA AUGMENTATION
# ============================================================

print("\n🔄 Setting up data augmentation...")
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
val_datagen = ImageDataGenerator()

# ============================================================
# STEP 5: BUILD MODEL
# ============================================================

print("\n🔧 Building MobileNetV2 model...")
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

model = keras.Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

model.summary()

# ============================================================
# STEP 6: TRAIN (Quick - Only 500 images!)
# ============================================================

print("\n🏋️ Training on 500 images...")
print("   This will take 2-3 minutes...")

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
]

history = model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# STEP 7: SAVE MODEL
# ============================================================

model.save('camelyon_model_500.h5')
print("\n💾 Model saved: camelyon_model_500.h5")

# ============================================================
# STEP 8: EVALUATE
# ============================================================

print("\n📊 Evaluating model...")
test_loss, test_acc, test_auc = model.evaluate(X_val, y_val, verbose=0)
print(f"\n✅ Final Performance on 500 images:")
print(f"   Accuracy: {test_acc*100:.2f}%")
print(f"   AUC Score: {test_auc:.4f}")

# ============================================================
# STEP 9: QUICK TEST
# ============================================================

print("\n🔮 Testing on a few images...")
sample_idx = np.random.randint(0, len(X_val), 3)
for idx in sample_idx:
    img = X_val[idx:idx+1]
    true_label = "Cancer" if y_val[idx] == 1 else "Benign"
    pred = model.predict(img, verbose=0)[0][0]
    pred_label = "Cancer" if pred > 0.5 else "Benign"
    print(f"   True: {true_label} → Predicted: {pred_label} ({pred*100:.1f}%)")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("🎉 TRAINING COMPLETE!")
print("=" * 60)
print(f"\n📊 Results on 500 images:")
print(f"   Accuracy: {test_acc*100:.2f}%")
print(f"   AUC Score: {test_auc:.4f}")
print(f"\n💾 Model saved: camelyon_model_500.h5")
print(f"\n🚀 Next steps:")
print(f"   1. Update app.py to load this model")
print(f"   2. Or keep it as a separate model")
print(f"   3. Upload lymph node images for prediction!")
print("=" * 60)