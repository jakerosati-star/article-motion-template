"""If Only the Tsar Knew art: the Nvidia eye behind Trump slowly turns (a few degrees each way, about its centre behind
his head) while he stays still; a gleam runs across the gold epaulettes and then the medal ribbons at 0.1s and again at
5s. Slow push-in. Seamless 10s loop.
Trump (head from the person matte, uniform and cape traced) is drawn over the turning background; the background
hidden behind him is filled in polar coordinates around the eye's centre (each ring continues around), so the logo's
bands carry on behind him when they turn. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
FG = np.load('fg2.npy').astype(np.float32)
FG = cv2.GaussianBlur(FG, (0, 0), 0.8)
C = (1050.0, 250.0); R = 1700.0

# ---- the background, rebuilt from the clean Nvidia logo -----------------------------------------------------------
# nvidia_eye.png is the eye mark from the official logo SVG (Wikimedia), rendered 2000px wide; logo_fit.txt holds the
# similarity transform (scale, rotation, translation) that lines it up with the art's bands (fitted on the visible
# background, ~98% agreement). The bands take the art's colours (gold / grey-blue, extrapolated smoothly from what is
# visible) and the gaps the paper white; halftone grain is copied from the visible background. Built on a padded
# canvas, so turning it never brings anything in from beyond the frame edges.
PAD = 420
CW_, CH_ = W + 2 * PAD, H + 2 * PAD
_s, _rot, _tx, _ty = map(float, open('logo_fit.txt').read().split())
_eye = (np.asarray(Image.open('nvidia_eye.png'))[..., 3].astype(np.float32) / 255)
_cs, _sn = math.cos(math.radians(_rot)), math.sin(math.radians(_rot))
_M = np.float32([[_s * _cs, -_s * _sn, _tx + PAD], [_s * _sn, _s * _cs, _ty + PAD]])
LOGO = cv2.warpAffine(_eye, _M, (CW_, CH_), flags=cv2.INTER_LINEAR)       # 1 = logo band, 0 = gap
artp = cv2.copyMakeBorder(art, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
vis = cv2.copyMakeBorder((FG < 0.02).astype(np.uint8), PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
vis = cv2.erode(vis, np.ones((7, 7), np.uint8)).astype(np.float32)
def field(cls_w):
    """colour of one class (band or gap), from visible pixels of that class, filled smoothly everywhere"""
    w8 = cv2.resize(vis * cls_w, (CW_ // 8, CH_ // 8), interpolation=cv2.INTER_AREA)
    c8 = cv2.resize(artp * (vis * cls_w)[..., None], (CW_ // 8, CH_ // 8), interpolation=cv2.INTER_AREA)
    out = np.zeros_like(c8); have = np.zeros(w8.shape, bool)
    for sg in (3, 8, 20, 50, 120):
        num = cv2.GaussianBlur(c8, (0, 0), sg); den = cv2.GaussianBlur(w8, (0, 0), sg)
        est = num / np.maximum(den, 1e-6)[..., None]
        put = (~have) & (den > 0.05)
        out[put] = est[put]; have |= put
    out[~have] = out[have].mean(0)
    return cv2.resize(cv2.GaussianBlur(out, (0, 0), 1.5), (CW_, CH_), interpolation=cv2.INTER_CUBIC)
band_core = (cv2.erode((LOGO > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))).astype(np.float32)
gap_core = (cv2.erode((LOGO < 0.5).astype(np.uint8), np.ones((9, 9), np.uint8))).astype(np.float32)
BANDC = field(band_core); GAPC = field(gap_core)
recon = BANDC * LOGO[..., None] + GAPC * (1 - LOGO[..., None])
# halftone grain: high-pass of the visible art, tiled into the hidden parts from a clean patch (same class)
hp = artp - cv2.GaussianBlur(artp, (0, 0), 4)
grain = hp * vis[..., None]; need = vis < 0.5
for dy, dx in [(0, -700), (0, 700), (0, -1100), (0, 1100), (-300, -900), (-300, 900), (300, 0), (-300, 0), (0, -1500), (0, 1500)]:
    src = np.roll(hp, (dy, dx), (0, 1)); sv = np.roll(vis, (dy, dx), (0, 1)) > 0.5
    sl = np.roll(LOGO, (dy, dx), (0, 1)) > 0.5
    ok = need & sv & (sl == (LOGO > 0.5))
    grain[ok] = src[ok]; need &= ~ok
for dy, dx in [(dy, dx) for dy in (-600, -300, 0, 300) for dx in (-1500, -1100, -700, -400, 400, 700, 1100, 1500)]:
    if not need.any(): break
    src = np.roll(hp, (dy, dx), (0, 1)); sv = np.roll(vis, (dy, dx), (0, 1)) > 0.5
    ok = need & sv
    grain[ok] = src[ok]; need &= ~ok
recon = recon + grain * (vis < 0.5)[..., None]
# the plate: the real art wherever the background shows, the reconstruction everywhere else (incl. beyond the frame)
fe = cv2.GaussianBlur(vis, (0, 0), 1.5)[..., None]
plate_p = artp * fe + recon * (1 - fe)
plate = plate_p[PAD:PAD + H, PAD:PAD + W]
BG = plate_p
FGC = art * FG[..., None]

# ---- gleams on the gold and the ribbons -------------------------------------------------------------------------
r, g, b = art[..., 0], art[..., 1], art[..., 2]
GOLD = ((r > 150) & (g > 105) & (b < 120) & (r - b > 60)).astype(np.float32) * FG
GOLD = cv2.GaussianBlur(GOLD, (0, 0), 1.0)
RIB = np.zeros((H, W), np.float32); cv2.fillPoly(RIB, [np.int32([(1080, 880), (1110, 845), (1470, 835), (1525, 960), (1090, 990)])], 1)
RIB = cv2.GaussianBlur(RIB, (0, 0), 2) * FG
def gleam(t):
    out = np.zeros((H, W), np.float32)
    for t0 in (0.10, 5.0):
        u = (t - t0) / 0.9                                      # across the epaulettes, left to right
        if 0 <= u < 1:
            pos = 150 + 1800 * u
            out += np.exp(-(((xx - pos) + 0.6 * (yy - 700)) / 45) ** 2) * math.sin(math.pi * u) ** 0.7 * GOLD
        u = (t - t0 - 0.55) / 0.6                               # then across the medal ribbons
        if 0 <= u < 1:
            pos = 1050 + 520 * u
            out += np.exp(-(((xx - pos) + 0.5 * (yy - 900)) / 30) ** 2) * math.sin(math.pi * u) ** 0.7 * RIB
    return out

def frame(t):
    ang = 3.0 * math.sin(TAU * t / P)                           # one slow turn each way per loop
    M = cv2.getRotationMatrix2D((C[0] + PAD, C[1] + PAD), ang, 1.0); M[0, 2] -= PAD; M[1, 2] -= PAD
    bg = cv2.warpAffine(BG, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    f = bg * (1 - FG[..., None]) + FGC
    gl = gleam(t)
    f = f + (255 - f) * np.clip(0.8 * gl, 0, 1)[..., None] * np.array([1, 0.96, 0.85], np.float32)
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 1050], [0, z, (1 - z) * 420]])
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
