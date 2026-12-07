"""Mar-a-Lago ID art: the frames get hung on the wall. Rampell's frame is there from the first frame and rocks as if
just hung; the menu (0.3s) and the Trump portrait (0.65s) pop onto the wall slightly large and tilted, then settle with
a decaying swing about the top of each frame. A gold glint sweeps across each frame as it settles. Near the end the
menu and the portrait pop back off (9.2-9.75s) so the loop restarts cleanly. Slow push-in.
Frames are cut by colour (the wall is the only purple); the wall behind them is rebuilt by copying stucco texture
from clean wall elsewhere. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

pur = ((b > g + 25) & (r > g + 15)).astype(np.uint8)
fg = cv2.morphologyEx(1 - pur, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
ids = [i for i in range(1, n) if st[i, 4] > 20000]
FR = {}
for i in ids:
    m = (lab == i).astype(np.uint8)
    ff = np.pad(1 - m, 1, constant_values=1).astype(np.uint8); mk = np.zeros((H + 4, W + 4), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 0); m = np.maximum(m, ff[1:-1, 1:-1])
    x, y, w, h = st[i, :4]
    key = 'rampell' if x < 600 else ('menu' if y < 300 else 'portrait')
    FR[key] = dict(m=cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8), piv=(x + w / 2.0, y + 10.0), box=(x, y, w, h))
ALL = np.clip(sum(f['m'] for f in FR.values()), 0, 1)

# ---- the wall behind them ------------------------------------------------------------------------------------------
hole = cv2.dilate((ALL > 0.01).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
# copied stucco keeps its fine texture but takes the wall's local brightness/colour: texture = copy minus its own
# (wall-only) blur; the base under the hole comes from the wall blurred and inpainted at low resolution
WALL = (~hole).astype(np.float32)
def mblur(img, wmask, s):
    num = cv2.GaussianBlur(img * wmask[..., None], (0, 0), s); den = cv2.GaussianBlur(wmask, (0, 0), s)[..., None]
    return num / np.maximum(den, 1e-3)
small = cv2.resize(np.clip(mblur(art, WALL, 25), 0, 255).astype(np.uint8), (W // 8, H // 8), interpolation=cv2.INTER_AREA)
hs = cv2.resize(hole.astype(np.uint8), (W // 8, H // 8), interpolation=cv2.INTER_NEAREST)
base = cv2.resize(cv2.inpaint(small, cv2.dilate(hs, np.ones((3, 3), np.uint8)) * 255, 6, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
base = cv2.GaussianBlur(base, (0, 0), 20)
plate = art.copy(); todo = hole.copy()
for dy, dx in [(0, 1050), (0, -1050), (520, 0), (-520, 0), (0, 700), (0, -700), (300, 900), (-300, -900), (540, 1000), (-540, -1000), (0, 1500), (0, -1500)]:
    src = np.roll(art, (dy, dx), (0, 1)); bad = np.roll(hole, (dy, dx), (0, 1))
    tex = src - mblur(src, (~bad).astype(np.float32), 25)
    ok = todo & ~bad
    plate[ok] = (base + tex)[ok]; todo &= ~ok
if todo.any():
    plate = cv2.inpaint(np.clip(plate, 0, 255).astype(np.uint8), todo.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA).astype(np.float32)
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]
plate = art * (1 - fe) + plate * fe
for f in FR.values():
    f['c'] = art * f['m'][..., None]
    f['gold'] = cv2.GaussianBlur(((r > 150) & (g > 100) & (b < 110)).astype(np.float32) * f['m'], (0, 0), 1.0)

def ease_out(u): u = min(1, max(0, u)); return 1 - (1 - u) ** 3
def eob(u, s=1.7): u = min(1, max(0, u)) - 1; return 1 + (s + 1) * u ** 3 + s * u ** 2
TIMES = {'rampell': None, 'menu': 0.30, 'portrait': 0.65}
def pose(key, t):
    """(scale, angle deg, alpha) for a frame"""
    t0 = TIMES[key]
    if key == 'rampell':
        return 1.0, 4.5 * math.exp(-t / 1.0) * math.sin(TAU * t / 0.9) * (1 - min(1, t / 3.5)) ** 2, 1.0
    if t < t0: return 0.0, 0.0, 0.0
    if t < 9.2:
        u = (t - t0) / 0.35
        s = 0.75 + 0.25 * eob(u)
        swing = 6.0 * math.exp(-(t - t0) / 0.9) * math.cos(TAU * (t - t0) / 0.85) * (1 - min(1, (t - t0) / 3.5)) ** 2
        return s, swing, min(1, u * 3)
    u = (t - 9.2) / 0.55                                  # pop back off
    return 1 - 0.25 * u * u, -4 * u, max(0, 1 - u ** 1.5)

def glint(key, t):
    t0 = 0.15 if key == 'rampell' else TIMES[key] + 0.3
    out = None
    for tt in (t0, t0 + 5.0):
        u = (t - tt) / 0.75
        if 0 <= u < 1:
            x, y, w, h = FR[key]['box']
            pos = x - 200 + (w + 400) * u
            gl = np.exp(-(((xx - pos) + 0.5 * (yy - y - h / 2)) / 40) ** 2) * math.sin(math.pi * u) ** 0.7
            out = gl if out is None else out + gl
    return out

def frame(t):
    f = plate.copy()
    for key in ('rampell', 'menu', 'portrait'):
        s, ang, al = pose(key, t)
        if al <= 0: continue
        Fd = FR[key]
        M = cv2.getRotationMatrix2D(Fd['piv'], ang, s)
        a_ = cv2.warpAffine(Fd['m'], M, (W, H), flags=cv2.INTER_LINEAR) * al
        c_ = cv2.warpAffine(Fd['c'], M, (W, H), flags=cv2.INTER_LINEAR) * al
        sh = cv2.GaussianBlur(np.roll(np.roll(a_, 14, 0), 8, 1), (0, 0), 14) * 0.45
        f = f * (1 - sh[..., None])
        gl = glint(key, t)
        if gl is not None:
            gm = cv2.warpAffine(Fd['gold'] * gl, M, (W, H), flags=cv2.INTER_LINEAR) * al
            c_ = c_ + (255 * a_[..., None] - c_) * np.clip(0.7 * gm, 0, 1)[..., None]
        f = f * (1 - a_[..., None]) + c_
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 960], [0, z, (1 - z) * 540]])
    return cv2.warpAffine(f, Mz, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        for t in map(float, sys.argv[1:]): Image.fromarray(np.clip(frame(t), 0, 255).astype(np.uint8)).save(f'_t{t:.2f}.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
