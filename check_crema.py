#!/usr/bin/env python3
from pathlib import Path
import os

CREMA_PATH = Path('data/CREMA-D')
files = list(CREMA_PATH.glob('*'))[:5]  # 5 files đầu

for f in files:
    size = f.stat().st_size
    # Đọc 4 bytes đầu
    with open(f, 'rb') as fp:
        header = fp.read(4)

    print(f"{f.name}")
    print(f"  Size: {size} bytes")
    print(f"  Header (hex): {header.hex()}")
    print()