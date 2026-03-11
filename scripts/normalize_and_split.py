#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
normalize_and_split.py - Chuẩn hóa & chia dữ liệu

Quy trình:
1. Load X_raw.npy, y_raw.npy từ Ngày 4
2. Chuẩn hóa dữ liệu (StandardScaler)
3. Chuyển emotion string → integer
4. Chia train/val/test (70/15/15)
5. Lưu 8 files output

Input:
  - data/X_raw.npy (8870, 240)
  - data/y_raw.npy (8870,)

Output:
  - data/X_train.npy (6209, 240)
  - data/y_train.npy (6209,)
  - data/X_val.npy (1330, 240)
  - data/y_val.npy (1330,)
  - data/X_test.npy (1331, 240)
  - data/y_test.npy (1331,)
  - data/scaler.pkl
  - data/emotion_mapping.pkl
"""

import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import random

# Set seed để reproducible
random.seed(42)
np.random.seed(42)

def main():

    print("\n" + "="*70)
    print("🔄 CHUẨN HÓA & CHIA DỮ LIỆU")
    print("="*70)

    # ===== BƯỚC 1: LOAD DỮ LIỆU =====
    print("\n📂 Bước 1: Load dữ liệu...")

    if not Path('data/X_raw.npy').exists():
        print("❌ Lỗi: data/X_raw.npy không tồn tại!")
        print("   Hãy chạy lại scripts/preprocess.py trước")
        return

    X_raw = np.load('data/X_raw.npy')
    y_raw = np.load('data/y_raw.npy')

    print(f"✅ Load xong:")
    print(f"   X_raw: {X_raw.shape}")  # (8870, 240)
    print(f"   y_raw: {y_raw.shape}")  # (8870,)

    # ===== BƯỚC 2: PHÂN TÍCH PHÂN BỐ CẢM XÚC =====
    print("\n📊 Bước 2: Phân tích phân bố cảm xúc...")

    unique_emotions = sorted(list(set(y_raw)))
    emotion_counts = {}

    for emotion in unique_emotions:
        count = (y_raw == emotion).sum()
        emotion_counts[emotion] = count

    print(f"   Tổng cảm xúc: {len(unique_emotions)}")
    print(f"\n   Phân bố:")
    for emotion in unique_emotions:
        count = emotion_counts[emotion]
        pct = (count / len(y_raw)) * 100
        bar = "█" * int(pct / 1)
        print(f"     {emotion:12} {count:5d} ({pct:5.1f}%) {bar}")

    # ===== BƯỚC 3: CHUẨN HÓA (NORMALIZATION) =====
    print("\n🔧 Bước 3: Chuẩn hóa dữ liệu...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Kiểm tra chuẩn hóa
    mean_check = X_scaled.mean(axis=0)
    std_check = X_scaled.std(axis=0)

    print(f"   Mean: {mean_check.mean():.8f} (nên ≈ 0)")
    print(f"   Std:  {std_check.mean():.8f} (nên ≈ 1)")

    # Lưu scaler
    with open('data/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   ✅ Lưu: data/scaler.pkl")

    # ===== BƯỚC 4: CHUYỂN EMOTION STRING → INTEGER =====
    print("\n🔤 Bước 4: Chuyển emotion sang số nguyên...")

    # Tạo mapping
    emotion_to_idx = {emotion: i for i, emotion in enumerate(unique_emotions)}
    idx_to_emotion = {i: emotion for emotion, i in emotion_to_idx.items()}

    print(f"   Mapping: {emotion_to_idx}")

    # Chuyển y
    y_idx = np.array([emotion_to_idx[label] for label in y_raw])

    # Lưu mapping
    with open('data/emotion_mapping.pkl', 'wb') as f:
        pickle.dump(emotion_to_idx, f)
    print(f"   ✅ Lưu: data/emotion_mapping.pkl")

    # ===== BƯỚC 5: CHIA DỮ LIỆU =====
    print("\n✂️  Bước 5: Chia train/val/test...")

    # Split 1: 70% train + 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y_idx,
        test_size=0.3,
        random_state=42,
        stratify=y_idx  # ← QUAN TRỌNG: Giữ tỉ lệ emotion trong mỗi split
    )

    # Split 2: 50% val + 50% test từ temp
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    print(f"   Train: {len(X_train):,} ({len(X_train)/len(X_scaled)*100:.1f}%)")
    print(f"   Val:   {len(X_val):,} ({len(X_val)/len(X_scaled)*100:.1f}%)")
    print(f"   Test:  {len(X_test):,} ({len(X_test)/len(X_scaled)*100:.1f}%)")

    # ===== BƯỚC 6: KIỂM TRA PHÂN BỐ EMOTION =====
    print(f"\n   📈 Train set emotion distribution:")
    for emotion in unique_emotions:
        idx = emotion_to_idx[emotion]
        count = (y_train == idx).sum()
        pct = (count / len(y_train)) * 100
        bar = "█" * int(pct / 2)
        print(f"     {emotion:12} {count:5d} ({pct:5.1f}%) {bar}")

    # ===== BƯỚC 7: LƯU DỮ LIỆU =====
    print(f"\n💾 Bước 7: Lưu dữ liệu...")

    np.save('data/X_train.npy', X_train)
    np.save('data/y_train.npy', y_train)
    np.save('data/X_val.npy', X_val)
    np.save('data/y_val.npy', y_val)
    np.save('data/X_test.npy', X_test)
    np.save('data/y_test.npy', y_test)

    print(f"   ✅ Lưu files thành công!")
    print(f"      X_train.npy ({X_train.shape})")
    print(f"      y_train.npy ({y_train.shape})")
    print(f"      X_val.npy ({X_val.shape})")
    print(f"      y_val.npy ({y_val.shape})")
    print(f"      X_test.npy ({X_test.shape})")
    print(f"      y_test.npy ({y_test.shape})")

    # ===== BƯỚC 8: TÍNH CLASS WEIGHTS (CHO NGÀY 6-7) =====
    print(f"\n⚖️  Bước 8: Tính class weights (cho training)...")

    from sklearn.utils.class_weight import compute_class_weight

    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))

    print(f"   Class weights (để cân bằng dữ liệu imbalanced):")
    for emotion in unique_emotions:
        idx = emotion_to_idx[emotion]
        weight = class_weight_dict[idx]
        print(f"     {emotion:12} weight = {weight:.4f}")

    # Lưu class weights
    with open('data/class_weights.pkl', 'wb') as f:
        pickle.dump(class_weight_dict, f)
    print(f"   ✅ Lưu: data/class_weights.pkl")

    # ===== TỔNG KẾT =====
    print(f"\n{'='*70}")
    print(f"✅ CHUẨN HÓA & CHIA DỮ LIỆU HOÀN THÀNH!")
    print(f"{'='*70}")

    print(f"""
📊 TÓMLẠI:

Input:
  ✓ X_raw.npy (8870, 240) - Raw features từ Ngày 4
  ✓ y_raw.npy (8870,) - Raw labels (string)

Output (9 files):
  ✓ data/X_train.npy ({X_train.shape})
  ✓ data/y_train.npy ({y_train.shape})
  ✓ data/X_val.npy ({X_val.shape})
  ✓ data/y_val.npy ({y_val.shape})
  ✓ data/X_test.npy ({X_test.shape})
  ✓ data/y_test.npy ({y_test.shape})
  ✓ data/scaler.pkl - Để denormalize prediction sau
  ✓ data/emotion_mapping.pkl - Để map integer → emotion name
  ✓ data/class_weights.pkl - Để train balanced

Tiếp theo (Ngày 6-7):
  1. Upload tất cả files lên Google Drive
  2. Huấn luyện CNN trên Google Colab
  3. Huấn luyện LSTM trên Google Colab
  4. Huấn luyện Bi-LSTM trên Google Colab
""")

if __name__ == '__main__':
    main()