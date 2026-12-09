"""Spies Like Us art: intercepted surveillance feed. Bursts of signal glitch (horizontal bands of the picture tear
sideways and flicker, with an RGB split) at 0.1s and 5.0s and a small one at 7.6s; a faint scan-line band rolls down
the frame all the time over fine monitor lines; glints catch Trump's eye and Huang's glasses. Slow push-in. The art is
whole-image black and white, so nothing is cut out. Seamless 10s loop. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
LINES = (0.93 + 0.07 * (np.sin(yy * math.pi / 2.0) ** 2))[..., None]        # fine monitor lines (2px)

BURSTS = [(0.10, 0.55, 1.0), (5.0, 0.5, 0.9), (7.6, 0.25, 0.5)]
rng = np.random.default_rng(3)
BANDS = [[(rng.uniform(0, H), rng.uniform(6, 60), rng.uniform(-90, 90)) for _ in range(9)] for _ in range(N)]
def glitch(t):
    """how strong the glitch is right now (0..1), flickering on and off within a burst"""
    i = int(round(t * FPS)) % N
    for t0, d, k in BURSTS:
        u = (t - t0) / d
        if 0 <= u < 1:
            on = rng_on[i]
            return k * on * (1 - u * 0.5)
    return 0.0
rng_on = (np.random.default_rng(4).random(N) > 0.3).astype(np.float32)

GLINTS = [(683, 238, 0.0), (1345, 408, 0.18), (1712, 392, 0.3)]
def glints(t):
    lay = Image.new('L', (W * 2, H * 2), 0); d = ImageDraw.Draw(lay); any_ = False
    for t0 in (0.45, 6.2):
        for x, y, dt in GLINTS:
            u = (t - t0 - dt) / 0.6
            if not 0 <= u < 1: continue
            s = math.sin(math.pi * u) * 34; w = max(1.5, s * 0.12); cx, cy = x * 2, y * 2; any_ = True
            d.polygon([(cx, cy - 2 * s), (cx + w, cy - w), (cx + 2 * s, cy), (cx + w, cy + w), (cx, cy + 2 * s), (cx - w, cy + w), (cx - 2 * s, cy), (cx - w, cy - w)], fill=255)
    if not any_: return None
    return np.asarray(lay.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255

def frame(t):
    f = art.copy()
    g = glitch(t)
    if g > 0:
        i = int(round(t * FPS)) % N
        for y0, h, dx in BANDS[i]:
            a, b = int(y0), int(min(H, y0 + h))
            if b <= a: continue
            f[a:b] = np.roll(art[a:b], int(dx * g), 1)
            f[a:b] = f[a:b] * (1 + 0.25 * g)                          # the torn bands flare
        sh = int(10 * g)
        f[..., 0] = np.roll(f[..., 0], sh, 1); f[..., 2] = np.roll(f[..., 2], -sh, 1)   # RGB split
    # rolling scan band (one pass down the frame every 2.5s) over fine lines
    pos = ((t / 2.5) % 1) * (H + 400) - 200
    band = np.exp(-((yy - pos) / 60) ** 2)[..., None]
    f = f * LINES + (255 - f) * band * 0.10
    gl = glints(t)
    if gl is not None:
        f = 255 - (255 - f) * (1 - np.clip(gl + cv2.GaussianBlur(gl, (0, 0), 6) * 0.8, 0, 1)[..., None])
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 1100], [0, z, (1 - z) * 380]])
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
