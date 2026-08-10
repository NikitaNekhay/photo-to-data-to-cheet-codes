import sys
from pathlib import Path
import cv2

src_dir = Path("out/panels")
dst_dir = Path("gh-pages/photos")
dst_dir.mkdir(parents=True, exist_ok=True)

MAX_WIDTH = 900
QUALITY = 78

files = sorted(src_dir.glob("*.png"))
total_in = total_out = 0
for i, f in enumerate(files, 1):
    im = cv2.imread(str(f))
    if im is None:
        print("skip (unreadable):", f.name)
        continue
    h, w = im.shape[:2]
    if w > MAX_WIDTH:
        k = MAX_WIDTH / w
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    out_path = dst_dir / (f.stem + ".jpg")
    cv2.imwrite(str(out_path), im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    total_in += f.stat().st_size
    total_out += out_path.stat().st_size
    if i % 50 == 0:
        print(f"{i}/{len(files)}")

print(f"done: {len(files)} files, {total_in/1e6:.1f}MB -> {total_out/1e6:.1f}MB")
