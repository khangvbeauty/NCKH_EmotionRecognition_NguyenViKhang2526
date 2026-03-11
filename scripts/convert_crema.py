#!/usr/bin/env python3
"""
convert_crema.py - Convert CREMA-D files (CAF) sang WAV chuẩn
"""

import subprocess
from pathlib import Path
from tqdm import tqdm

CREMA_PATH = Path('data/CREMA-D')

# Tìm TẤT CẢ files (không chỉ .wav)
files = list(CREMA_PATH.glob('*'))
files = [f for f in files if f.is_file()]  # Chỉ lấy files, không folder

print(f"Tìm thấy {len(files)} files cần convert...")

success = 0
errors = 0
skipped = 0

for f in tqdm(files, desc="Converting"):
    # Bỏ qua file đã convert thành công
    if f.suffix == '.wav' and f.stat().st_size > 10000:  # Đã convert
        skipped += 1
        continue

    output_file = f.with_name(f.stem).with_suffix('.wav')
    tmp = output_file.with_suffix('.tmp.wav')

    try:
        # ffmpeg sẽ tự detect format, không cần -f hay codec
        result = subprocess.run(
            ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
             '-i', str(f),
             '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
             str(tmp)],
            capture_output=True, text=True, timeout=10
        )

        if result.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
            if output_file.exists() and output_file != f:
                output_file.unlink()
            tmp.rename(output_file)

            # Xóa file gốc nếu nó khác
            if f != output_file and f.exists():
                f.unlink()

            success += 1
        else:
            if tmp.exists():
                tmp.unlink()
            errors += 1

    except subprocess.TimeoutExpired:
        print(f"\n⏱️ Timeout: {f.name}")
        if tmp.exists():
            tmp.unlink()
        errors += 1
    except Exception as e:
        print(f"\n❌ Exception {f.name}: {str(e)[:100]}")
        if tmp.exists():
            tmp.unlink()
        errors += 1

print(f"\n{'=' * 60}")
print(f"✅ Thành công: {success}")
print(f"⏭️  Bỏ qua (đã convert): {skipped}")
print(f"❌ Lỗi: {errors}")
print(f"{'=' * 60}")