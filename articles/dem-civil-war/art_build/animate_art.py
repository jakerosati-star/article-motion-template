"""Democratic Party's civil war art: a victory celebration. Gold, red and white confetti is already falling on the first
frame and keeps raining down behind the donkey and trophy (they are masked out of it: the background is the only blue);
a gleam sweeps across the gold trophy and sparkle stars pop around it at 0.2s and 5.2s. Slow push-in. Seamless 10s loop
(every confetti piece falls a whole number of times per loop). Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
BG = cv2.GaussianBlur(((b - r > 40) & (b > 110)).astype(np.float32), (0, 0), 1.2)       # the blue background
_gold = ((r > 140) & (r - b > 70)).astype(np.uint8)
_box = np.zeros((H, W), np.uint8); _box[560:1045, 1230:1585] = 1
TROPHY = cv2.morphologyEx(_gold * _box, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) * _box * (BG < 0.5)
TROPHY = cv2.GaussianBlur(TROPHY.astype(np.float32), (0, 0), 1.0)

# ---- confetti ---------------------------------------------------------------------------------------------------
rng = np.random.default_rng(12)
NC = 170
C_X = rng.uniform(-40, W + 40, NC); C_PH = rng.uniform(0, 1, NC); C_K = rng.integers(1, 4, NC)     # falls per loop
C_SW = rng.uniform(10, 45, NC); C_SWF = rng.integers(1, 4, NC); C_SZ = rng.uniform(9, 17, NC)
C_SPIN = rng.integers(2, 7, NC); C_ROT0 = rng.uniform(0, TAU, NC); C_TURN = rng.integers(-2, 3, NC)
PAL = [(255, 196, 48), (240, 170, 30), (228, 0, 43), (255, 255, 255), (255, 214, 90)]
C_COL = [PAL[i] for i in rng.integers(0, len(PAL), NC)]
SS = 4
def confetti(t):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for i in range(NC):
        u = (t / P * C_K[i] + C_PH[i]) % 1
        y = -40 + u * (H + 80)
        x = C_X[i] + C_SW[i] * math.sin(TAU * (u * C_SWF[i]) + i)
        ang = C_ROT0[i] + TAU * C_TURN[i] * u
        flip = math.cos(TAU * C_SPIN[i] * u + i)                  # tumbling: the piece foreshortens as it flips
        w_, h_ = C_SZ[i] * 0.55, C_SZ[i] * 0.5 * max(0.12, abs(flip))
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(x + ca * px - sa * py, y + sa * px + ca * py) for px, py in ((-w_, -h_), (w_, -h_), (w_, h_), (-w_, h_))]
        shade = 0.72 + 0.28 * abs(flip)
        c = tuple(int(v * shade) for v in C_COL[i])
        d.polygon(pts, fill=c + (255,))
    return lay

# ---- trophy gleam + sparkles ----------------------------------------------------------------------------------------
def gleam(t):
    gl = np.zeros((H, W), np.float32)
    for t0 in (0.2, 5.2):
        u = (t - t0) / 0.8
        if 0 <= u < 1:
            pos = 1180 + 470 * u
            gl += np.exp(-(((xx - pos) + 0.55 * (yy - 760)) / 30) ** 2) * math.sin(math.pi * u) ** 0.7
    return gl * TROPHY
SPARKS = [(1305, 600, 0.00, 1.0), (1540, 700, 0.12, 0.8), (1450, 640, 0.25, 0.6), (1265, 830, 0.35, 0.7), (1395, 905, 0.45, 0.55)]
def sparkles(t):
    lay = Image.new('L', (W * 2, H * 2), 0); d = ImageDraw.Draw(lay)
    for t0 in (0.2, 5.2):
        for sx, sy, dt, k in SPARKS:
            u = (t - t0 - dt) / 0.5
            if not 0 <= u < 1: continue
            s = math.sin(math.pi * u) * 46 * k
            cx, cy = sx * 2, sy * 2; w_ = max(1.5, s * 0.16)
            d.polygon([(cx, cy - 2 * s), (cx + w_, cy - w_), (cx + 2 * s, cy), (cx + w_, cy + w_), (cx, cy + 2 * s), (cx - w_, cy + w_), (cx - 2 * s, cy), (cx - w_, cy - w_)], fill=255)
    a = np.asarray(lay.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
    return a

def frame(t):
    f = art.copy()
    cf = np.asarray(confetti(t)).astype(np.float32); ca = cf[..., 3:] / 255 * BG[..., None]
    f = f * (1 - ca) + cf[..., :3] * ca                                   # behind the donkey and trophy
    gl = gleam(t)
    f = f + (255 - f) * np.clip(0.75 * gl, 0, 1)[..., None] * np.array([1, 0.95, 0.8], np.float32)
    sp = sparkles(t)
    if sp.max() > 0:
        glow = cv2.GaussianBlur(sp, (0, 0), 7)
        f = 255 - (255 - f) * (1 - np.clip(sp + 0.6 * glow, 0, 1)[..., None] * np.array([1, 0.97, 0.85], np.float32))
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 1150], [0, z, (1 - z) * 560]])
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
