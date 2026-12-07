"""MAGA men revolt art: the comic speed lines boil (a hand-drawn jitter: the lines turn a fraction of a degree about
their focal point every two frames) and the NOW HIRING sign throbs - it swells slightly and its lettering glows - with
a strong first beat at 0.1s, then a gentle pulse. The guy on the couch never moves. Slow push-in. Seamless 10s loop.
Foreground (guy + couch + cap + sign + legs) by colour (the background is the only yellow/orange) plus a traced cap
and sign. Behind them the speed lines are continued along their own rays from the focal point (540, 621), which they
converge on (fitted from the line directions). Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
F = (540.0, 621.0)
FG = cv2.GaussianBlur(np.load('fg2.npy').astype(np.float32), (0, 0), 0.8)

# sign: its quad (+ the wire legs) as its own layer, so it can swell
S = 4; _m = np.zeros((H * S, W * S), np.uint8)
cv2.fillPoly(_m, [np.int32([(x * S, y * S) for x, y in [(1083, 155), (1893, 155), (1886, 780), (1098, 718)]])], 255, cv2.LINE_AA)
SIGN = cv2.resize(_m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
_legs = np.zeros((H, W), np.float32)
for x0, x1 in ((1300, 1325), (1620, 1645)): _legs[700:945, x0:x1] = 1
_legs[748:770, 1300:1645] = 1                                       # the crossbar wire
SIGN = np.maximum(SIGN * (FG > 0.3), _legs * (art.mean(2) < 110))
SIGN = cv2.GaussianBlur(SIGN, (0, 0), 0.7)
FG = np.maximum(FG, SIGN)                                           # the wires are foreground too
GUY = np.clip(FG - SIGN, 0, 1)
LETTERS = cv2.GaussianBlur(((b > 110) & (r > 200)).astype(np.float32) * SIGN, (0, 0), 0.8)
SC = (1490.0, 470.0)

# ---- background: speed lines continued along their rays -----------------------------------------------------------
hole = cv2.dilate((FG > 0.02).astype(np.uint8), np.ones((9, 9), np.uint8))
R = 2300.0; PW, PH = 1600, 2880
pol = cv2.warpPolar(art, (PW, PH), F, R, cv2.WARP_POLAR_LINEAR)
ph = cv2.warpPolar(hole.astype(np.float32), (PW, PH), F, R, cv2.WARP_POLAR_LINEAR) > 0.01
_ang = np.arange(PH)[:, None] * TAU / PH; _rad = np.arange(PW)[None, :] * R / PW
_px = F[0] + _rad * np.cos(_ang); _py = F[1] + _rad * np.sin(_ang)
pin = (_px >= 1) & (_px <= W - 2) & (_py >= 1) & (_py <= H - 2)        # polar sample lies inside the frame
valid = ~ph & pin
idx = np.where(valid, np.arange(PW)[None, :], -1)
fwd = np.maximum.accumulate(idx, 1)                                 # nearest visible inward along the ray
idx2 = np.where(valid, np.arange(PW)[None, :], PW * 10)
bwd = np.minimum.accumulate(idx2[:, ::-1], 1)[:, ::-1]               # nearest visible outward
cols = np.arange(PW)[None, :]
choose = np.where(bwd < PW * 10, bwd, fwd)                           # prefer the outer part of the same ray
choose = np.where((fwd >= 0) & ((cols - fwd) < (bwd - cols)), fwd, choose)
rows = np.arange(PH)[:, None].repeat(PW, 1)
ok = choose >= 0
filled = pol.copy(); filled[ok] = pol[rows[ok], choose[ok]]
rowok = valid.any(1)
for k in range(1, PH):                                              # rays with nothing visible: nearest angle
    if rowok.all(): break
    for s in (k, -k):
        src = np.roll(filled, s, 0); sv = np.roll(rowok, s)
        put = (~rowok) & sv
        filled[put] = src[put]; rowok = rowok | put
plate = cv2.warpPolar(filled, (W, H), F, R, cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP)
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
plate = art * (1 - fe) + plate * fe
GUYC = art * GUY[..., None]; SIGNC = art * SIGN[..., None]
# the sign's shadow on the ground stays put (it is not drawn with speed lines)
SHADOW = np.zeros((H, W), np.float32); cv2.ellipse(SHADOW, (1488, 935), (340, 85), 0, 0, 360, 1, -1)
SHADOW = cv2.GaussianBlur(SHADOW, (0, 0), 12)

rng = np.random.default_rng(9)
BOIL = rng.choice([-1.0, -0.5, 0.5, 1.0], N // 2)
BOIL[0] = 0.0
def boil(t):
    i = int(round(t * FPS)) % N
    return 0.6 * BOIL[i // 2]

def throb(t):
    v = 0.0
    u = t - 0.10                                                     # the first beat: strong
    if u >= 0: v = max(v, math.exp(-u / 0.35) * min(1, u / 0.08))
    v = max(v, 0.35 * (0.5 - 0.5 * math.cos(TAU * t / 1.25)) * min(1, max(0, (t - 0.8) / 0.6)) * (1 - min(1, max(0, (t - 9.2) / 0.6))))
    return v

def frame(t):
    M = cv2.getRotationMatrix2D(F, boil(t), 1.0)
    f = cv2.warpAffine(plate, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = f * (1 - SHADOW[..., None]) + plate * SHADOW[..., None]
    f = f * (1 - GUY[..., None]) + GUYC
    k = throb(t)
    sc = 1 + 0.035 * k
    Ms = np.float32([[sc, 0, (1 - sc) * SC[0]], [0, sc, (1 - sc) * SC[1]]])
    sa = cv2.warpAffine(SIGN, Ms, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    sc_ = cv2.warpAffine(SIGNC, Ms, (W, H), flags=cv2.INTER_LINEAR)
    le = cv2.warpAffine(LETTERS, Ms, (W, H), flags=cv2.INTER_LINEAR)
    glow = cv2.GaussianBlur(le, (0, 0), 10) * 0.8 * k
    f = f * (1 - sa) + sc_
    f = 255 - (255 - f) * (1 - np.clip(0.9 * le * k + glow, 0, 1)[..., None] * np.array([1, 0.92, 0.92], np.float32))
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 1000], [0, z, (1 - z) * 520]])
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
