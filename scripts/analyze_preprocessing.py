#!/usr/bin/env python3
"""Phân tích kết quả preprocessing"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dữ liệu
X_raw = np.load('data/X_raw.npy')
y_raw = np.load('data/y_raw.npy')
df = pd.read_csv('data/metadata.csv')

print(f"\n📊 PHÂN TÍCH PREPROCESSING")
print(f"="*70)

# Cơ bản
print(f"\n📐 Kích thước:")
print(f"  X_raw: {X_raw.shape}")  # (8870, 240)
print(f"  y_raw: {y_raw.shape}")  # (8870,)

# Thống kê features
print(f"\n📈 Thống kê Features:")
print(f"  Mean: {X_raw.mean():.4f}")
print(f"  Std:  {X_raw.std():.4f}")
print(f"  Min:  {X_raw.min():.4f}")
print(f"  Max:  {X_raw.max():.4f}")

# Thống kê emotion
print(f"\n😊 Phân bố cảm xúc:")
emotion_counts = pd.Series(y_raw).value_counts().sort_index()
for emotion, count in emotion_counts.items():
    pct = (count / len(y_raw)) * 100
    print(f"  {emotion:12} {count:5d} ({pct:5.1f}%)")

# Thống kê dataset
print(f"\n📂 Thống kê Dataset:")
dataset_counts = df['dataset'].value_counts()
for dataset, count in dataset_counts.items():
    pct = (count / len(df)) * 100
    print(f"  {dataset:12} {count:5d} ({pct:5.1f}%)")

# Vẽ histogram
print(f"\n📊 Vẽ biểu đồ...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Histogram emotion
ax1 = axes[0, 0]
emotion_counts.plot(kind='bar', ax=ax1, color='skyblue', edgecolor='navy')
ax1.set_title('Phân bố Cảm xúc', fontsize=12, fontweight='bold')
ax1.set_ylabel('Số lượng')
ax1.set_xlabel('')
ax1.grid(True, alpha=0.3, axis='y')

# Histogram feature values
ax2 = axes[0, 1]
ax2.hist(X_raw.flatten(), bins=50, color='lightcoral', edgecolor='darkred')
ax2.set_title('Phân bố giá trị Features', fontsize=12, fontweight='bold')
ax2.set_xlabel('Giá trị')
ax2.set_ylabel('Tần suất')
ax2.grid(True, alpha=0.3)

# Dataset distribution
ax3 = axes[1, 0]
dataset_counts.plot(kind='bar', ax=ax3, color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
ax3.set_title('Phân bố Dataset', fontsize=12, fontweight='bold')
ax3.set_ylabel('Số lượng')
ax3.set_xlabel('')
ax3.grid(True, alpha=0.3, axis='y')

# Feature dimensionality
ax4 = axes[1, 1]
feature_means = np.mean(np.abs(X_raw), axis=0)
ax4.plot(feature_means, color='navy', linewidth=1.5)
ax4.fill_between(range(len(feature_means)), feature_means, alpha=0.3)
ax4.set_title('Mean Absolute Value per Feature', fontsize=12, fontweight='bold')
ax4.set_xlabel('Feature Index')
ax4.set_ylabel('Mean Absolute Value')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/preprocessing_analysis.png', dpi=150, bbox_inches='tight')
print(f"✅ Hình đã lưu: results/preprocessing_analysis.png")
plt.close()

print(f"\n{'='*70}")
print(f"✅ PHÂN TÍCH XONG!")
print(f"{'='*70}")