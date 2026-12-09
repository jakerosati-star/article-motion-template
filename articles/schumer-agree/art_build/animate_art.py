"""Schumer art: an end-of-an-era sunset. The sky deepens from blue toward dusk (warm low on the horizon, deeper blue
above), warm golden light rakes across the Capitol, and Schumer (kept black and white) catches a faint warm rim on the
side facing the dome; it peaks mid-loop and eases back, so the loop is seamless. A glint catches the Statue of Freedom
at 0.2s (and again at 5.2s). Slow push-in. Masks by colour: the sky is the only blue, Schumer the grey on the left.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
sat = art.max(2) - art.min(2)
SKY = cv2.GaussianBlur(((b > r + 45) & (b > 120)).astype(np.float32), (0, 0), 1.2)
_s = ((sat < 22) & (xx < 1010) & (SKY < 0.5) & ~((xx > 885) & (yy > 745))).astype(np.uint8)   # not the Capitol's lower-left columns
_s = cv2.morphologyEx(_s, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(_s, 8); _s = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
_ff = np.pad(1 - _s, 1, constant_values=1).astype(np.uint8); _mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(_ff, _mk, (0, 0), 0); _s = np.maximum(_s, _ff[1:-1, 1:-1])
SCHUMER = cv2.GaussianBlur(_s.astype(np.float32), (0, 0), 1.0) * (1 - SKY)
CAP = np.clip(1 - SKY - SCHUMER, 0, 1)
# rim: the part of Schumer near his right-hand edge (facing the dome)
RIM = np.clip(SCHUMER - cv2.warpAffine(SCHUMER, np.float32([[1, 0, 26], [0, 1, 0]]), (W, H)), 0, 1)
RIM = cv2.GaussianBlur(RIM, (0, 0), 9) * SCHUMER
# raking light across the Capitol: brightest upper left of the dome, falling off to the lower right
RAKE = np.clip(1.15 - ((xx - 900) * 0.55 + (yy - 150)) / 1300, 0.2, 1.15)
# dusk sky colours: warm near the horizon (low), deep blue up top
v = np.clip(yy / H, 0, 1)[..., None]
DUSK = np.array([38, 62, 128], np.float32) * (1 - v) ** 1.2 + np.array([236, 146, 96], np.float32) * (1 - (1 - v) ** 1.2)
SKYLUM = art.mean(2, keepdims=True) / max(1.0, float(np.median(art.mean(2)[SKY > 0.9])))   # keep the paper texture

def amt(t): return 0.5 - 0.5 * math.cos(TAU * t / P)            # 0 at the loop point, 1 mid-loop
def sparkle(t):
    lay = Image.new('L', (W * 2, H * 2), 0); d = ImageDraw.Draw(lay); hit = False
    for t0 in (0.2, 5.2):
        for x, y, dt, k in ((1162, 72, 0.0, 1.0), (1186, 152, 0.15, 0.6)):
            u = (t - t0 - dt) / 0.6
            if not 0 <= u < 1: continue
            s = math.sin(math.pi * u) * 40 * k; w = max(1.5, s * 0.12); cx, cy = x * 2, y * 2; hit = True
            d.polygon([(cx, cy - 2 * s), (cx + w, cy - w), (cx + 2 * s, cy), (cx + w, cy + w), (cx, cy + 2 * s), (cx - w, cy + w), (cx - 2 * s, cy), (cx - w, cy - w)], fill=255)
    return np.asarray(lay.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255 if hit else None

def frame(t):
    a = amt(t) * 0.75
    sky = DUSK * SKYLUM
    f = art * (1 - (a * SKY)[..., None]) + sky * (a * SKY)[..., None]
    warm = np.array([1.10, 0.93, 0.72], np.float32)
    capl = art * (1 + (warm - 1) * a) * (1 + 0.22 * a * (RAKE[..., None] - 0.6))
    f = f * (1 - CAP[..., None]) + capl * CAP[..., None]
    f = 255 - (255 - f) * (1 - (0.45 * a * RIM)[..., None] * np.array([1.0, 0.72, 0.42], np.float32))
    sp = sparkle(t)
    if sp is not None:
        f = 255 - (255 - f) * (1 - np.clip(sp + cv2.GaussianBlur(sp, (0, 0), 7) * 0.9, 0, 1)[..., None] * np.array([1, 0.97, 0.88], np.float32))
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 900], [0, z, (1 - z) * 420]])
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
