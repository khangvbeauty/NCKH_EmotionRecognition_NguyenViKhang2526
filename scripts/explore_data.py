#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
explore_data.py - Khám phá RAVDESS & CREMA-D dataset

Mục tiêu:
1. Đếm số files và kiểm tra cấu trúc
2. Lấy thông tin từng file audio (sample rate, duration)
3. Phân tích phân bố cảm xúc
4. Vẽ waveform mẫu
5. Vẽ biểu đồ phân bố cảm xúc
"""

import librosa
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


# ===== PHẦN 1: HÀM PHỤ TRỢ =====

def count_files(dataset_path):
    """Đếm số file .wav trong thư mục"""
    files = list(Path(dataset_path).rglob('*.wav'))
    return files


def analyze_ravdess_structure(files):
    """
    Phân tích cảm xúc từ RAVDESS filename

    Cấu trúc: 01-01-01-01-01-01-01.wav
    Vị trí 5 (index 4) = emotion code:
      01=neutral, 02=calm, 03=happy, 04=sad,
      05=angry, 06=fearful, 07=disgust, 08=surprised
    """
    emotion_map = {
        1: 'neutral', 2: 'calm', 3: 'happy', 4: 'sad',
        5: 'angry', 6: 'fearful', 7: 'disgust', 8: 'surprised'
    }

    emotions = defaultdict(int)
    errors = 0

    for f in files:
        try:
            parts = f.stem.split('-')
            emotion_code = int(parts[2])
            emotion = emotion_map.get(emotion_code, 'unknown')
            emotions[emotion] += 1
        except Exception as e:
            errors += 1

    return dict(emotions), errors


def analyze_crema_structure(files):
    """
    Phân tích cảm xúc từ CREMA-D filename

    Cấu trúc: 1001_DEF_ANG_XX.wav
    Vị trí 3 (index 2) = emotion code:
      HAP=happy, SAD=sad, ANG=angry,
      FEA=fearful, DIS=disgust, NEU=neutral
    """
    emotion_map = {
        'HAP': 'happy', 'SAD': 'sad', 'ANG': 'angry',
        'FEA': 'fearful', 'DIS': 'disgust', 'NEU': 'neutral'
    }

    emotions = defaultdict(int)
    errors = 0

    for f in files:
        try:
            parts = f.stem.split('_')
            emotion_code = parts[2]
            emotion = emotion_map.get(emotion_code, 'unknown')
            emotions[emotion] += 1
        except Exception as e:
            errors += 1

    return dict(emotions), errors


def get_audio_info(audio_path, sr=16000):
    """
    Lấy thông tin file audio

    Returns:
        dict: {sr, duration, samples, error}
    """
    try:
        audio, sr_actual = librosa.load(str(audio_path), sr=sr)
        duration = len(audio) / sr
        return {
            'sr': sr,
            'duration': duration,
            'samples': len(audio),
            'error': None
        }
    except Exception as e:
        return {
            'sr': None,
            'duration': None,
            'samples': None,
            'error': str(e)
        }


def print_section(title):
    """In header section"""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_subsection(title):
    """In subheader"""
    print(f"\n{title}")
    print(f"{'-' * 70}")


# ===== PHẦN 2: MAIN LOGIC =====

def main():
    print_section("🔍 KHÁM PHÁ DATASET EMOTION RECOGNITION")

    # ===== PHẦN 2.1: RAVDESS =====
    print_subsection("📊 1. RAVDESS DATASET")

    ravdess_path = Path('data/RAVDESS')

    if not ravdess_path.exists():
        print(f"❌ Lỗi: Thư mục {ravdess_path} không tồn tại!")
        print(f"   Link tải: https://zenodo.org/record/1188976")
        return

    # Đếm files
    ravdess_files = count_files(ravdess_path)
    print(f"✅ Tìm thấy {len(ravdess_files):,} file RAVDESS")

    # Phân tích cảm xúc
    emotions_r, errors_r = analyze_ravdess_structure(ravdess_files)

    if not emotions_r:
        print("❌ Không thể phân tích cảm xúc!")
        return

    print(f"\n📈 Phân bố cảm xúc RAVDESS:")
    total_r = sum(emotions_r.values())
    for emotion in sorted(emotions_r.keys()):
        count = emotions_r[emotion]
        percentage = (count / total_r) * 100
        bar_length = int(percentage / 2)
        bar = "█" * bar_length
        print(f"  {emotion:12} {count:4d} ({percentage:5.1f}%) {bar}")

    # Lấy thông tin file mẫu
    first_file_r = ravdess_files[0]
    info_r = get_audio_info(first_file_r)

    if info_r['error'] is None:
        print(f"\n🎵 Thông tin file mẫu: {first_file_r.name}")
        print(f"  Sample rate: {info_r['sr']:,} Hz (16 kHz)")
        print(f"  Duration: {info_r['duration']:.2f} giây")
        print(f"  Số mẫu: {info_r['samples']:,} samples")

    # ===== PHẦN 2.2: CREMA-D =====
    print_subsection("📊 2. CREMA-D DATASET")

    crema_path = Path('data/CREMA-D')

    if not crema_path.exists():
        print(f"❌ Lỗi: Thư mục {crema_path} không tồn tại!")
        print(f"   Link tải: https://github.com/CheyneyComputerScience/CREMA-D")
        return

    # Đếm files
    crema_files = count_files(crema_path)
    print(f"✅ Tìm thấy {len(crema_files):,} file CREMA-D")

    # Phân tích cảm xúc
    emotions_c, errors_c = analyze_crema_structure(crema_files)

    if not emotions_c:
        print("❌ Không thể phân tích cảm xúc!")
        return

    print(f"\n📈 Phân bố cảm xúc CREMA-D:")
    total_c = sum(emotions_c.values())
    for emotion in sorted(emotions_c.keys()):
        count = emotions_c[emotion]
        percentage = (count / total_c) * 100
        bar_length = int(percentage / 2)
        bar = "█" * bar_length
        print(f"  {emotion:12} {count:4d} ({percentage:5.1f}%) {bar}")

    # Lấy thông tin file mẫu
    first_file_c = crema_files[0]
    info_c = get_audio_info(first_file_c)

    if info_c['error'] is None:
        print(f"\n🎵 Thông tin file mẫu: {first_file_c.name}")
        print(f"  Sample rate: {info_c['sr']:,} Hz (16 kHz)")
        print(f"  Duration: {info_c['duration']:.2f} giây")
        print(f"  Số mẫu: {info_c['samples']:,} samples")

    # ===== PHẦN 2.3: TỔNG HỢP =====
    print_subsection("📊 3. TỔNG HỢP DỮ LIỆU")

    total_files = len(ravdess_files) + len(crema_files)
    ravdess_pct = (len(ravdess_files) / total_files) * 100
    crema_pct = (len(crema_files) / total_files) * 100

    print(f"✅ Tổng cộng: {total_files:,} files")
    print(f"   RAVDESS: {len(ravdess_files):,} ({ravdess_pct:.1f}%)")
    print(f"   CREMA-D: {len(crema_files):,} ({crema_pct:.1f}%)")

    # Tính dung lượng
    all_files = ravdess_files + crema_files
    total_size_bytes = sum(f.stat().st_size for f in all_files)
    total_size_gb = total_size_bytes / (1024 ** 3)

    print(f"\n💾 Dung lượng tổng: {total_size_gb:.2f} GB")

    # ===== PHẦN 2.4: VẼ WAVEFORM MẪU =====
    print_subsection("🎵 4. VẼ WAVEFORM MẪU")

    try:
        # Lấy 1 file từ RAVDESS
        sample_file = ravdess_files[0]
        audio, sr = librosa.load(str(sample_file), sr=16000)

        print(f"File mẫu: {sample_file.name}")

        # Tạo hình
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle(f'Waveform: {sample_file.name}', fontsize=16, fontweight='bold')

        # Toàn bộ waveform
        time_axis = np.arange(len(audio)) / sr
        axes[0].plot(time_axis, audio, color='navy', linewidth=0.5)
        axes[0].set_title("Toàn bộ file (3 giây)", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Thời gian (giây)")
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(True, alpha=0.3)

        # Zoom 2 giây đầu
        time_axis_zoom = np.arange(sr * 2) / sr
        axes[1].plot(time_axis_zoom, audio[:sr * 2], color='navy', linewidth=0.7)
        axes[1].set_title("Chi tiết (2 giây đầu)", fontsize=12, fontweight='bold')
        axes[1].set_xlabel("Thời gian (giây)")
        axes[1].set_ylabel("Amplitude")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('results/waveform_sample.png', dpi=150, bbox_inches='tight')
        print(f"✅ Hình waveform đã lưu: results/waveform_sample.png")
        plt.close()

    except Exception as e:
        print(f"❌ Lỗi vẽ waveform: {e}")

    # ===== PHẦN 2.5: VẼ PHÂN BỐ CẢM XÚC =====
    print_subsection("📊 5. VẼ PHÂN BỐ CẢM XÚC")

    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Phân bố Cảm xúc', fontsize=16, fontweight='bold')

        # RAVDESS
        emotions_r_sorted = sorted(emotions_r.items(), key=lambda x: x[1], reverse=True)
        names_r, counts_r = zip(*emotions_r_sorted)
        colors_r = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA15E', '#BC6C25', '#8B7355']

        axes[0].bar(names_r, counts_r, color=colors_r[:len(names_r)], edgecolor='black', linewidth=1.5)
        axes[0].set_title('RAVDESS (1,440 files)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Số lượng', fontsize=11)
        axes[0].set_xlabel('Cảm xúc', fontsize=11)
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_xticklabels(names_r, rotation=45, ha='right')

        # Thêm giá trị trên mỗi cột
        for i, count in enumerate(counts_r):
            axes[0].text(i, count + 5, str(count), ha='center', va='bottom', fontsize=9)

        # CREMA-D
        emotions_c_sorted = sorted(emotions_c.items(), key=lambda x: x[1], reverse=True)
        names_c, counts_c = zip(*emotions_c_sorted)
        colors_c = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA15E']

        axes[1].bar(names_c, counts_c, color=colors_c[:len(names_c)], edgecolor='black', linewidth=1.5)
        axes[1].set_title('CREMA-D (7,442 files)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Số lượng', fontsize=11)
        axes[1].set_xlabel('Cảm xúc', fontsize=11)
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].set_xticklabels(names_c, rotation=45, ha='right')

        # Thêm giá trị trên mỗi cột
        for i, count in enumerate(counts_c):
            axes[1].text(i, count + 50, str(count), ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig('results/emotion_distribution.png', dpi=150, bbox_inches='tight')
        print(f"✅ Hình phân bố cảm xúc đã lưu: results/emotion_distribution.png")
        plt.close()

    except Exception as e:
        print(f"❌ Lỗi vẽ biểu đồ: {e}")

    # ===== PHẦN 2.6: TỔNG KẾT =====
    print_subsection("✅ HOÀN THÀNH")

    print(f"""
Dữ liệu sẵn sàng! Tiếp theo là:
  Ngày 3: Viết script preprocess.py
  Ngày 4: Chạy preprocess đầy đủ để trích MFCC từ tất cả 8882 files
  Ngày 5: Chuẩn hóa dữ liệu & chia train/val/test
""")


if __name__ == '__main__':
    main()