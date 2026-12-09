"""Trump and Natalie art: the locket sways on its chain (a gentle pendulum about the top of the chain, already moving
on frame 0), gold glints run across both halves at 0.2s and 5.2s, and the blurred collage behind drifts slowly the
other way for depth. Slow push-in. Seamless 10s loop.
Locket (with chain and both pictures) from the isnet matte, holes filled; the collage behind it is rebuilt by a
low-resolution inpaint (it is already soft) plus film grain. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
m = (np.load('locket_isnet.npy').astype(np.float32) > 0.5).astype(np.uint8)
ff = np.pad(1 - m, 1, constant_values=1).astype(np.uint8); mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(ff, mk, (0, 0), 0); m = np.maximum(m, ff[1:-1, 1:-1])
soft = np.load('locket_isnet.npy').astype(np.float32)
LOCKET = np.maximum(soft, cv2.erode(m, np.ones((5, 5), np.uint8)).astype(np.float32))
LC = art * LOCKET[..., None]
PIV = (1240.0, -40.0)                                          # top of the chain, just above the frame

# the collage behind the locket
hole = cv2.dilate(m, np.ones((25, 25), np.uint8))
S = 4
sm = cv2.resize(art.astype(np.uint8), (W // S, H // S), interpolation=cv2.INTER_AREA)
hs = cv2.resize(hole, (W // S, H // S), interpolation=cv2.INTER_NEAREST)
fill = cv2.resize(cv2.inpaint(sm, cv2.dilate(hs, np.ones((3, 3), np.uint8)) * 255, 15, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
fill = cv2.GaussianBlur(fill, (0, 0), 6)
grain = cv2.GaussianBlur(np.random.default_rng(2).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.7)[..., None] * 3
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 6)[..., None]
PLATE = art * (1 - fe) + (fill + grain) * fe

r, g, b = art[..., 0], art[..., 1], art[..., 2]
_ppl = np.zeros((H, W), np.uint8)                              # the two photo windows (gold rims stay outside them)
for _pts in ([(285, 330), (420, 320), (560, 420), (700, 330), (830, 360), (840, 560), (700, 760), (600, 880), (450, 820), (300, 660), (255, 470)],
             [(1060, 420), (1180, 320), (1300, 360), (1420, 320), (1530, 380), (1560, 520), (1500, 720), (1380, 850), (1220, 860), (1100, 700), (1060, 560)]):
    cv2.fillPoly(_ppl, [np.int32(_pts)], 1)
_ppl = cv2.GaussianBlur(_ppl.astype(np.float32), (0, 0), 8)
GOLD = cv2.GaussianBlur(((r > 150) & (g > 110) & (b < 140) & (r - b > 60)).astype(np.float32) * LOCKET * (1 - _ppl), (0, 0), 1)   # the gold only, not the photos
def glint(t):
    out = None
    for t0 in (0.2, 5.2):
        u = (t - t0) / 0.9
        if 0 <= u < 1:
            pos = 120 + 1600 * u
            gl = np.exp(-(((xx - pos) + 0.45 * (yy - 500)) / 55) ** 2) * math.sin(math.pi * u) ** 0.7
            out = gl if out is None else out + gl
    return out

def frame(t):
    ang = 1.6 * math.sin(TAU * t * 3 / P)                      # three swings a loop
    drift = 14 * math.sin(TAU * t / P)
    Mb = np.float32([[1.03, 0, -0.03 * 960 + drift], [0, 1.03, -0.03 * 540]])   # a touch larger so drift never shows an edge
    f = cv2.warpAffine(PLATE, Mb, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    M = cv2.getRotationMatrix2D(PIV, ang, 1.0)
    a = cv2.warpAffine(LOCKET, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    c = cv2.warpAffine(LC, M, (W, H), flags=cv2.INTER_LINEAR)
    gl = glint(t)
    if gl is not None:
        gm = cv2.warpAffine(GOLD, M, (W, H), flags=cv2.INTER_LINEAR) * gl
        c = c + (255 * a - c) * np.clip(0.75 * gm, 0, 1)[..., None]
    sh = cv2.GaussianBlur(np.roll(np.roll(a[..., 0], 18, 0), 10, 1), (0, 0), 16) * 0.35   # soft shadow on the collage
    f = f * (1 - sh[..., None]) * (1 - a) + c
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 900], [0, z, (1 - z) * 520]])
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
