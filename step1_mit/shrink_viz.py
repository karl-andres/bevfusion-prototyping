"""Keep a few visualization frames, downscaled to JPEG, so they are small enough to commit.

tools/visualize.py writes one PNG per validation frame per view:
  <src>/<det|seg>/<camera-0..5|lidar|map>/<timestamp>-<token>.png

Usage: python shrink_viz.py <src dir> <dst dir>
"""
import os
import sys

from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
KEEP_FRAMES = 4          # frames kept per view, evenly spaced through the set
KEEP_VIEWS = {"camera-0", "lidar", "map"}
MAX_WIDTH = 960

kept = 0
for model in sorted(os.listdir(src)):
    for view in sorted(os.listdir(os.path.join(src, model))):
        if view not in KEEP_VIEWS:
            continue
        d = os.path.join(src, model, view)
        files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        if not files:
            continue
        step = max(1, len(files) // KEEP_FRAMES)
        for f in files[::step][:KEEP_FRAMES]:
            im = Image.open(os.path.join(d, f)).convert("RGB")
            if im.width > MAX_WIDTH:
                im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)))
            out_dir = os.path.join(dst, model, view)
            os.makedirs(out_dir, exist_ok=True)
            im.save(os.path.join(out_dir, f[:-4] + ".jpg"), quality=80)
            kept += 1
print("kept %d images under %s" % (kept, dst))
