"""
Cancer Detection — Using YOUR breast-cancer.csv
================================================
Dataset : breast-cancer.csv (569 samples, 30 features)
Target  : diagnosis → M = Malignant (Cancer), B = Benign (No Cancer)

HOW TO RUN:
  1. Place breast-cancer.csv in the same folder as this file
  2. Run: python cancer_detection_model.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score,
                              precision_score, recall_score, f1_score)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import joblib

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("=" * 60)
print("   CANCER DETECTION — BREAST CANCER WISCONSIN DATASET")
print("=" * 60)


# ══════════════════════════════════════════════════════════════
# STEP 1 — LOAD YOUR breast-cancer.csv
# ══════════════════════════════════════════════════════════════
print("\n[STEP 1] Loading breast-cancer.csv ...")

df = pd.read_csv("breast-cancer.csv")
df.drop(columns=['id'], errors='ignore', inplace=True)

print(f"  Shape      : {df.shape}")
print(f"  Malignant  : {(df['diagnosis']=='M').sum()} samples")
print(f"  Benign     : {(df['diagnosis']=='B').sum()} samples")
print(f"  Null values: {df.isnull().sum().sum()}")


# ══════════════════════════════════════════════════════════════
# STEP 2 — EDA
# ══════════════════════════════════════════════════════════════
print("\n[STEP 2] EDA ...")

# Class Distribution
plt.figure(figsize=(6, 4))
counts = df['diagnosis'].value_counts()
bars = plt.bar(['Benign (B)', 'Malignant (M)'],
               [counts['B'], counts['M']],
               color=['#2ecc71', '#e74c3c'], width=0.5)
for bar, count in zip(bars, [counts['B'], counts['M']]):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 5, str(count),
             ha='center', fontsize=12, fontweight='bold')
plt.title('Class Distribution', fontsize=14, fontweight='bold')
plt.ylabel('Samples'); plt.ylim(0, max(counts) + 60)
plt.tight_layout()
plt.savefig('01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 01_class_distribution.png")

# Correlation Heatmap
plt.figure(figsize=(16, 13))
corr = df.drop(columns=['diagnosis']).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdYlGn', linewidths=0.2,
            linecolor='white', cbar_kws={'shrink': 0.7})
plt.title('Feature Correlation Heatmap', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 02_correlation_heatmap.png")

# Boxplots
mean_features = [c for c in df.columns if '_mean' in c][:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, feat in zip(axes.flatten(), mean_features):
    sns.boxplot(data=df, x='diagnosis', y=feat,
                palette={'M': '#e74c3c', 'B': '#2ecc71'}, ax=ax, width=0.5)
    ax.set_title(feat.replace('_', ' ').title(), fontsize=11, fontweight='bold')
plt.suptitle('Feature Distribution: M vs B', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('03_feature_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 03_feature_boxplots.png")


# ══════════════════════════════════════════════════════════════
# STEP 3 — PREPROCESSING
# ══════════════════════════════════════════════════════════════
print("\n[STEP 3] Preprocessing ...")

le = LabelEncoder()
df['target'] = le.fit_transform(df['diagnosis'])   # B=0, M=1

X = df.drop(columns=['diagnosis', 'target'])
y = df['target']

# 70 / 15 / 15 split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)
joblib.dump(scaler, 'scaler.pkl')
print("  Saved: scaler.pkl")


# ══════════════════════════════════════════════════════════════
# STEP 4 — TRAIN 4 ML MODELS & COMPARE
# ══════════════════════════════════════════════════════════════
print("\n[STEP 4] Training ML Models ...")

models = {
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150,
                                                       learning_rate=0.1, random_state=42),
    "SVM":                 SVC(kernel='rbf', C=10, gamma='scale',
                               probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    results[name] = {
        'acc':    accuracy_score(y_test, y_pred),
        'prec':   precision_score(y_test, y_pred),
        'rec':    recall_score(y_test, y_pred),
        'f1':     f1_score(y_test, y_pred),
        'auc':    roc_auc_score(y_test, y_proba),
        'model':  model, 'y_pred': y_pred, 'y_proba': y_proba
    }
    print(f"  {name:22s} → Acc: {results[name]['acc']*100:.2f}%  AUC: {results[name]['auc']*100:.2f}%")

# Model Comparison Chart
metrics_df = pd.DataFrame({
    n: [v['acc'], v['prec'], v['rec'], v['f1'], v['auc']]
    for n, v in results.items()
}, index=['Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])

metrics_df.T.plot(kind='bar', figsize=(13, 6), colormap='Set2', edgecolor='white')
plt.title('Model Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Score'); plt.ylim(0.85, 1.01)
plt.xticks(rotation=15, ha='right')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('04_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 04_model_comparison.png")


# ══════════════════════════════════════════════════════════════
# STEP 5 — BEST MODEL DETAILED EVALUATION
# ══════════════════════════════════════════════════════════════
best_name = max(results, key=lambda k: results[k]['auc'])
best      = results[best_name]
rf_model  = results['Random Forest']['model']

print(f"\n[STEP 5] Best Model: {best_name} (AUC={best['auc']*100:.2f}%)")
joblib.dump(rf_model, 'rf_cancer_model.pkl')
print("  Saved: rf_cancer_model.pkl")

# Confusion Matrix
cm = confusion_matrix(y_test, best['y_pred'])
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'],
            linewidths=1, linecolor='white', annot_kws={'size': 18})
plt.title(f'{best_name} — Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual'); plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('05_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 05_confusion_matrix.png")

# ROC Curves
plt.figure(figsize=(9, 7))
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    plt.plot(fpr, tpr, lw=2.5, color=color,
             label=f"{name} (AUC={res['auc']:.4f})")
plt.plot([0,1],[0,1],'k--', lw=1.5, alpha=0.5)
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curves — All Models', fontsize=14, fontweight='bold')
plt.legend(fontsize=10); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('06_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 06_roc_curves.png")

# Feature Importance
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top15 = importances.nlargest(15).sort_values()
plt.figure(figsize=(10, 7))
plt.barh(top15.index, top15.values,
         color=plt.cm.Reds(np.linspace(0.4, 0.9, 15)))
plt.title('Top 15 Feature Importances (Random Forest)',
          fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('07_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 07_feature_importance.png")

print("\n  Classification Report:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Benign', 'Malignant']))


# ══════════════════════════════════════════════════════════════
# STEP 6 — 5-FOLD CROSS VALIDATION
# ══════════════════════════════════════════════════════════════
print("\n[STEP 6] 5-Fold Cross Validation ...")

X_all_sc  = scaler.transform(X)
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf_model, X_all_sc, y, cv=cv, scoring='accuracy')

print(f"  Scores : {[f'{s*100:.2f}%' for s in cv_scores]}")
print(f"  Mean   : {cv_scores.mean()*100:.2f}%  ±  {cv_scores.std()*100:.2f}%")

plt.figure(figsize=(8, 4))
plt.bar(range(1, 6), cv_scores*100, color='#e74c3c', alpha=0.85, width=0.5)
plt.axhline(cv_scores.mean()*100, color='#2c3e50', linestyle='--', lw=2,
            label=f'Mean: {cv_scores.mean()*100:.2f}%')
plt.title('5-Fold Cross Validation', fontsize=14, fontweight='bold')
plt.xlabel('Fold'); plt.ylabel('Accuracy (%)'); plt.ylim(85, 100)
plt.legend(); plt.tight_layout()
plt.savefig('08_cross_validation.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 08_cross_validation.png")


# ══════════════════════════════════════════════════════════════
# STEP 7 — NEURAL NETWORK (Deep Learning on tabular data)
# ══════════════════════════════════════════════════════════════
print("\n[STEP 7] Neural Network ...")

nn_model = keras.Sequential([
    layers.Input(shape=(X_train_sc.shape[1],)),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])
nn_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)
nn_model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_auc', patience=15,
                                   restore_best_weights=True, mode='max'),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=5)
]

history = nn_model.fit(
    X_train_sc, y_train,
    epochs=100, batch_size=32,
    validation_data=(X_val_sc, y_val),
    callbacks=callbacks, verbose=1
)

nn_proba = nn_model.predict(X_test_sc).flatten()
nn_pred  = (nn_proba > 0.5).astype(int)
nn_acc   = accuracy_score(y_test, nn_pred)
nn_auc   = roc_auc_score(y_test, nn_proba)
print(f"\n  Neural Network → Accuracy: {nn_acc*100:.2f}%  AUC: {nn_auc*100:.2f}%")

# Training History Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['accuracy'],     label='Train', color='#e74c3c', lw=2)
axes[0].plot(history.history['val_accuracy'], label='Val',   color='#3498db', lw=2)
axes[0].set_title('NN Accuracy', fontsize=13, fontweight='bold')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(history.history['loss'],     label='Train', color='#e74c3c', lw=2)
axes[1].plot(history.history['val_loss'], label='Val',   color='#3498db', lw=2)
axes[1].set_title('NN Loss', fontsize=13, fontweight='bold')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('09_nn_training_history.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 09_nn_training_history.png")

nn_model.save('nn_cancer_model.keras')
print("  Saved: nn_cancer_model.keras")


# ══════════════════════════════════════════════════════════════
# STEP 8 — PREDICT A SINGLE PATIENT
# ══════════════════════════════════════════════════════════════
print("\n[STEP 8] Single Patient Prediction ...")

sample    = X_test.iloc[[0]]
sample_sc = scaler.transform(sample)
actual    = "Malignant (M)" if y_test.iloc[0] == 1 else "Benign (B)"
rf_prob   = rf_model.predict_proba(sample_sc)[0][1]
nn_prob   = float(nn_model.predict(sample_sc)[0][0])

print(f"\n  Patient Sample → Actual: {actual}")
print(f"  Random Forest  → {'Malignant' if rf_prob>0.5 else 'Benign'} ({rf_prob*100:.1f}% cancer)")
print(f"  Neural Network → {'Malignant' if nn_prob>0.5 else 'Benign'} ({nn_prob*100:.1f}% cancer)")


# ══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ALL DONE! SUMMARY")
print("="*60)
print(f"  Dataset        : breast-cancer.csv ({len(df)} samples)")
print(f"  Best ML Model  : {best_name}  →  {best['acc']*100:.2f}% accuracy")
print(f"  ROC-AUC        : {best['auc']*100:.2f}%")
print(f"  Neural Network : {nn_acc*100:.2f}% accuracy")
print(f"\n  Files saved    : rf_cancer_model.pkl, nn_cancer_model.keras,")
print(f"                   scaler.pkl, 9 chart PNG files")
print(f"\n  Next step → run:  python app.py")
print(f"  Then open  →      http://localhost:5000")
print("="*60)