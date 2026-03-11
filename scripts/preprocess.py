# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preprocess.py - Trích đặc trưng âm thanh từ datasets

Quy trình:
1. Load file .wav
2. Chuẩn hóa độ dài (3 giây = 48000 samples)
3. Trích MFCC (40 hệ số)
4. Trích Delta (40 hệ số)
5. Trích Delta-Delta (40 hệ số)
6. Lưu features + labels

Output:
- X_raw.npy: (8882, 120) - features
- y_raw.npy: (8882,) - emotion labels (string)
- metadata.csv: (8882,) - thông tin từng file
"""

import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ===== CẤU HÌNH =====

CONFIG = {
    'sr': 16000,  # Sample rate (Hz)
    'duration': 3.0,  # Độ dài file (giây)
    'n_mfcc': 40,  # Số hệ số MFCC
}

RAVDESS_EMOTION_MAP = {
    1: 'neutral', 2: 'calm', 3: 'happy', 4: 'sad',
    5: 'angry', 6: 'fearful', 7: 'disgust', 8: 'surprised'
}

CREMA_EMOTION_MAP = {
    'HAP': 'happy', 'SAD': 'sad', 'ANG': 'angry',
    'FEA': 'fearful', 'DIS': 'disgust', 'NEU': 'neutral'
}


# ===== CÁC HÀM XỬ LÝ =====

class AudioProcessor:
    """Xử lý file âm thanh"""

    def __init__(self, sr=16000, duration=3.0, n_mfcc=40):
        self.sr = sr
        self.duration = duration
        self.n_mfcc = n_mfcc
        self.samples = int(sr * duration)

    def load_and_normalize(self, audio_path):
        """
        Tải file và chuẩn hóa độ dài

        Args:
            audio_path (str): Đường dẫn file .wav

        Returns:
            np.ndarray: Audio đã chuẩn hóa (48000,)
        """
        try:
            # Load
            audio, _ = librosa.load(str(audio_path), sr=self.sr)

            # Chuẩn hóa độ dài
            if len(audio) > self.samples:
                audio = audio[:self.samples]
            else:
                audio = np.pad(audio, (0, self.samples - len(audio)), mode='constant')

            return audio

        except Exception as e:
            print(f"❌ Lỗi load {audio_path}: {e}")
            return None

    def extract_features(self, audio):
        """
        Trích đặc trưng MFCC + Delta + Delta-Delta

        Args:
            audio (np.ndarray): Audio đã chuẩn hóa (48000,)

        Returns:
            np.ndarray: Feature vector (120,)
                - MFCC mean: 40
                - MFCC std: 40
                - Delta mean: 20 (không dùng vì lớn quá)
                - Delta std: 20
        """
        try:
            # === MFCC ===
            # Shape: (n_mfcc, time_steps) = (40, ~188)
            mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)

            # Thống kê: mean + std qua time axis
            mfcc_mean = np.mean(mfcc, axis=1)  # (40,)
            mfcc_std = np.std(mfcc, axis=1)  # (40,)

            # === DELTA (1st derivative) ===
            delta = librosa.feature.delta(mfcc)
            delta_mean = np.mean(delta, axis=1)  # (40,)
            delta_std = np.std(delta, axis=1)  # (40,)

            # === DELTA-DELTA (2nd derivative) ===
            delta2 = librosa.feature.delta(mfcc, order=2)
            delta2_mean = np.mean(delta2, axis=1)  # (40,)
            delta2_std = np.std(delta2, axis=1)  # (40,)

            # === KẾT HỢP ===
            features = np.concatenate([
                mfcc_mean,  # 40
                mfcc_std,  # 40
                delta_mean,  # 40
                delta_std,  # 40
                delta2_mean,  # 40
                delta2_std  # 40
            ])
            # Tổng: 240 chiều

            return features

        except Exception as e:
            print(f"❌ Lỗi trích features: {e}")
            return None

    def process(self, audio_path):
        """Full pipeline"""
        audio = self.load_and_normalize(audio_path)
        if audio is None:
            return None

        features = self.extract_features(audio)
        return features


# ===== PHẦN TRỤ TRÁCH =====

def extract_emotion_ravdess(filename):
    """Trích emotion từ RAVDESS filename"""
    try:
        parts = filename.split('-')
        emotion_code = int(parts[2])
        return RAVDESS_EMOTION_MAP.get(emotion_code, 'unknown')
    except:
        return 'unknown'


def extract_emotion_crema(filename):
    """Trích emotion từ CREMA-D filename"""
    try:
        parts = filename.split('_')
        emotion_code = parts[2]
        return CREMA_EMOTION_MAP.get(emotion_code, 'unknown')
    except:
        return 'unknown'


def process_dataset(dataset_path, dataset_name, extract_emotion_fn):
    """
    Xử lý toàn bộ dataset

    Args:
        dataset_path (str): Đường dẫn thư mục dataset
        dataset_name (str): Tên dataset ('RAVDESS' hoặc 'CREMA-D')
        extract_emotion_fn: Hàm trích emotion

    Returns:
        list: Danh sách dict với keys [features, emotion, dataset, filename]
    """

    processor = AudioProcessor(
        sr=CONFIG['sr'],
        duration=CONFIG['duration'],
        n_mfcc=CONFIG['n_mfcc']
    )

    dataset_path = Path(dataset_path)
    files = list(dataset_path.rglob('*.wav'))

    print(f"\n📂 Processing {dataset_name}: {len(files)} files")

    data = []
    errors = 0

    # Dùng tqdm để hiển thị progress bar
    for audio_file in tqdm(files, desc=f"Processing {dataset_name}"):
        try:
            # Trích emotion
            emotion = extract_emotion_fn(audio_file.stem)
            if emotion == 'unknown':
                continue

            # Xử lý audio
            features = processor.process(str(audio_file))
            if features is None:
                errors += 1
                continue

            # Lưu vào data
            data.append({
                'features': features,
                'emotion': emotion,
                'dataset': dataset_name,
                'filename': audio_file.name
            })

        except Exception as e:
            errors += 1
            continue

    print(f"✅ Xử lý xong: {len(data)} files thành công, {errors} lỗi")

    return data


# ===== MAIN =====

def main():
    print("\n" + "=" * 70)
    print("🔄 PREPROCESSING - TRÍCH ĐẶC TRƯNG TỪ TẤT CẢ FILES")
    print("=" * 70)

    # ===== PHẦN 1: RAVDESS =====
    ravdess_data = process_dataset(
        'data/RAVDESS',
        'RAVDESS',
        extract_emotion_ravdess
    )

    if not ravdess_data:
        print("❌ Lỗi: Không xử lý được RAVDESS!")
        return

    # ===== PHẦN 2: CREMA-D =====
    crema_data = process_dataset(
        'data/CREMA-D',
        'CREMA-D',
        extract_emotion_crema
    )

    if not crema_data:
        print("❌ Lỗi: Không xử lý được CREMA-D!")
        return

    # ===== PHẦN 3: KẾT HỢP =====
    print("\n" + "-" * 70)
    print("📊 Kết hợp dữ liệu")
    print("-" * 70)

    all_data = ravdess_data + crema_data

    print(f"✅ Tổng: {len(all_data):,} samples")

    # ===== PHẦN 4: PHÂN TÍCH PHÂN BỐ =====
    print(f"\n📈 Phân bố cảm xúc:")
    emotion_counts = {}
    for item in all_data:
        emotion = item['emotion']
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    for emotion in sorted(emotion_counts.keys()):
        count = emotion_counts[emotion]
        pct = (count / len(all_data)) * 100
        bar = "█" * int(pct / 2)
        print(f"  {emotion:12} {count:5d} ({pct:5.1f}%) {bar}")

    # ===== PHẦN 5: LƯU DỮ LIỆU =====
    print(f"\n💾 Lưu dữ liệu...")

    # Tách features và labels
    X_raw = np.array([item['features'] for item in all_data])
    y_raw = np.array([item['emotion'] for item in all_data])

    print(f"  X_raw shape: {X_raw.shape}")  # (8882, 240)
    print(f"  y_raw shape: {y_raw.shape}")  # (8882,)

    # Lưu numpy
    np.save('data/X_raw.npy', X_raw)
    np.save('data/y_raw.npy', y_raw)
    print(f"✅ Lưu: data/X_raw.npy, data/y_raw.npy")

    # Lưu metadata
    df = pd.DataFrame([
        {
            'emotion': item['emotion'],
            'dataset': item['dataset'],
            'filename': item['filename']
        }
        for item in all_data
    ])

    df.to_csv('data/metadata.csv', index=False)
    print(f"✅ Lưu: data/metadata.csv")

    # ===== PHẦN 6: THỐNG KÊ =====
    print(f"\n📊 Thống kê đặc trưng:")
    print(f"  Mean: {X_raw.mean():.4f}")
    print(f"  Std:  {X_raw.std():.4f}")
    print(f"  Min:  {X_raw.min():.4f}")
    print(f"  Max:  {X_raw.max():.4f}")

    print("\n" + "=" * 70)
    print("✅ PREPROCESSING HOÀN THÀNH!")
    print("=" * 70)
    print(f"""
Tiếp theo (Ngày 4):
  1. Chuẩn hóa dữ liệu (StandardScaler)
  2. Chia train/val/test (70/15/15)
  3. Lưu các file .npy cho huấn luyện
""")


if __name__ == '__main__':
    main()