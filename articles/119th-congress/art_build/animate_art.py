"""119th Congress art: the flames lick and waver upward (scrolling noise displacement on the fire only) and flicker in
brightness; embers rise through the frame; a faint heat shimmer runs over the background. Johnson is a rigid cut-out
that never moves; the flicker of the fire is reflected in both lenses of his glasses. Everything is periodic in 10s.
Johnson matte = max(u2net_human_seg, isnet) with the folder hand firmed up. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
JM = np.array(Image.open('johnson_matte.png')).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
# plate behind Johnson so the moving background never drags his edge
hole = cv2.dilate((JM > 0.02).astype(np.uint8), np.ones((31, 31), np.uint8)); valid = 1 - hole.astype(np.float32)
v = cv2.GaussianBlur(valid, (0, 0), 25)
low = cv2.GaussianBlur(art * valid[..., None], (0, 0), 25) / np.maximum(v, 1e-4)[..., None]
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 4)[..., None]
BG = art * (1 - hs) + low * hs
JI = art * JM[..., None]
# fire mask: warm and bright, the lit dome columns damped
dome = ((xx > 530) & (xx < 1410) & (yy < 515)).astype(np.float32)
FIRE = np.clip((r - b - 70) / 80, 0, 1) * np.clip((r - 120) / 80, 0, 1)
FIRE = cv2.GaussianBlur(FIRE * (1 - 0.85 * cv2.GaussianBlur(dome, (0, 0), 20)), (0, 0), 6)

# vertically tileable smooth noise (period H), scrolled 2 tiles per loop -> seamless
rng = np.random.default_rng(3)
def tnoise(scale, seed):
    rr = np.random.default_rng(seed); h, w = H // scale + 1, W // scale + 3
    n = rr.standard_normal((h, w)).astype(np.float32)
    n = cv2.resize(np.concatenate([n, n, n, n], 0), (w * scale, 4 * h * scale), interpolation=cv2.INTER_CUBIC)
    per = h * scale
    n = n[per:3 * per, :W]                 # two clean periods (cubic edge effects stay outside)
    return n / (n.std() + 1e-6), per
NX1, NY1, NB, NS = tnoise(60, 1), tnoise(60, 2), tnoise(110, 3), tnoise(14, 4)


def scroll(nz, t, k):
    n, per = nz
    off = int(round((k * t / P) * per)) % per
    return n[off:off + H]


# embers
EM = []
for i in range(80):
    EM.append((rng.uniform(0, W), int(rng.integers(1, 4)), rng.random(), rng.uniform(1.4, 3.6), rng.uniform(10, 40), rng.random()))

LENS = [((921, 164), (37, 24), -4), ((1030, 179), (35, 25), 6)]
LM = np.zeros((H, W), np.float32)
for c, ax, ang in LENS: cv2.ellipse(LM, c, ax, ang, 0, 360, 1.0, -1)
LM = cv2.GaussianBlur(LM, (0, 0), 3)


def fire_bg(t):
    w = 2 * math.pi * t / P
    dx = 3.5 * scroll(NX1, t, 4)[:, :W] * FIRE + 1.0 * scroll(NS, t, 6)[:, :W]
    dy = 7.5 * scroll(NY1, t, 4)[:, :W] * FIRE + 0.8 * scroll(NS, t, 5)[::-1][:, :W]
    f = cv2.remap(BG, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fl = cv2.remap(FIRE, xx + dx, yy + dy, cv2.INTER_LINEAR)
    br = 1 + (0.16 * scroll(NB, t, 3)[:, :W] + 0.07 * math.sin(11 * w)) * fl
    return f * br[..., None], br


def embers(t, f):
    L = np.zeros((H, W), np.float32)
    for x0, n, ph, sz, sw, sp in EM:
        u = (n * t / P + ph) % 1.0
        y = H + 40 - u * (H + 120); x = x0 + sw * math.sin(2 * math.pi * (2 * u + sp)) + 60 * u
        a = min(u / 0.08, 1) * min((1 - u) / 0.25, 1) * (0.6 + 0.4 * math.sin(2 * math.pi * (5 * u + sp)) ** 2)
        R = int(sz * 4); x0i, x1i, y0i, y1i = int(x) - R, int(x) + R + 1, int(y) - R, int(y) + R + 1
        if x1i < 0 or x0i >= W or y1i < 0 or y0i >= H: continue
        x0c, x1c, y0c, y1c = max(x0i, 0), min(x1i, W), max(y0i, 0), min(y1i, H)
        d2 = (xx[y0c:y1c, x0c:x1c] - x) ** 2 + (yy[y0c:y1c, x0c:x1c] - y) ** 2
        L[y0c:y1c, x0c:x1c] = np.maximum(L[y0c:y1c, x0c:x1c], a * (np.exp(-d2 / (2 * (sz * 0.55) ** 2)) + 0.35 * np.exp(-d2 / (2 * (sz * 1.8) ** 2))))
    col = np.float32([255, 196, 110])
    return 255 - (255 - f) * (1 - L[..., None] * col / 255)


def glasses(t, f, br):
    # reflect the (mirrored, shrunk) left-hand fire into each lens, flickering with it
    src = f[120:520, 120:620][:, ::-1]
    lvl = float(br[150:500, 150:600].mean())
    out = f
    for (cx, cy), (ax, ay), _ in LENS:
        w2, h2 = 2 * ax + 8, 2 * ay + 8
        patch = cv2.resize(src, (w2, h2), interpolation=cv2.INTER_AREA)
        canvas = np.zeros_like(f); y0, x0 = cy - h2 // 2, cx - w2 // 2
        canvas[y0:y0 + h2, x0:x0 + w2] = patch
        k = np.clip((canvas.max(2) - 90) / 165, 0, 1)[..., None]
        a = (LM[..., None] * k * (0.55 + 1.6 * (lvl - 1)))
        out = 255 - (255 - out) * (1 - np.clip(a, 0, 0.85) * canvas / 255)
    return out


def frame(t):
    t = t % P
    f, br = fire_bg(t)
    f = embers(t, f)
    f = f * (1 - JM[..., None]) + JI
    return glasses(t, f, br)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.4, 2.5, 6.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'c119_test.png')
        Image.fromarray(np.hstack([x[110:240, 860:1100] for x in fr[:4]])).resize((1920, 260)).save(S + 'c119_glass.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
