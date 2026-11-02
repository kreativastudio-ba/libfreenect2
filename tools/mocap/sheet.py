#!/usr/bin/env python3
"""Contact sheet of blender_check.py renders next to kinect_mocap --ir images: one row per frame, columns IR (true
view, as a camera sees the person), the rig seen from the Kinect laid over the IR (if rendered), front, side.

  python3 sheet.py render_dir ir_dir out.png
"""
import glob, os, re, sys
from PIL import Image, ImageDraw

rdir, idir, out = sys.argv[1:4]
frames = sorted(int(re.findall(r'(\d+)', os.path.basename(p))[0]) for p in glob.glob(os.path.join(rdir, 'front_*.png')))
H = 320
rows = []
for f in frames:
    ims = []
    ir = os.path.join(idir, '%05d.pgm' % f)
    if os.path.exists(ir):
        ims.append(Image.open(ir).convert('RGB'))
        k = os.path.join(rdir, 'kinect_%05d.png' % f)
        if os.path.exists(k):
            ims.append(Image.blend(ims[-1], Image.open(k).convert('RGB').resize(ims[-1].size), 0.55))
    for v in ('front', 'side'):
        ims.append(Image.open(os.path.join(rdir, '%s_%05d.png' % (v, f))).convert('RGB'))
    ims = [im.resize((int(im.width * H / im.height), H)) for im in ims]
    row = Image.new('RGB', (sum(im.width for im in ims), H), 'white')
    x = 0
    for im in ims:
        row.paste(im, (x, 0)); x += im.width
    ImageDraw.Draw(row).text((4, 4), 'frame %d' % f, fill=(255, 255, 0))
    rows.append(row)
sheet = Image.new('RGB', (max(r.width for r in rows), H * len(rows)), 'white')
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * H))
sheet.save(out)
print(out, sheet.size)
