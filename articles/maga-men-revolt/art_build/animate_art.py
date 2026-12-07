"""MAGA men revolt art: the sign is a glowing screen. It flickers, and flashes between NOW HIRING and GET A JOB! (a
fresh panel painted in the sign's own style, sign_job.png) with a TV-glitch cut each time; its red light spills onto the
background and onto the guy (a reflected glow strongest on his side facing it). The comic speed lines boil gently (a
slow hand-drawn jitter about their focal point). The guy on the couch never moves. Slow push-in. Seamless 10s loop.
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
BOIL = rng.choice([-1.0, -0.5, 0.5, 1.0], N // 4)
BOIL[0] = 0.0
def boil(t):
    i = int(round(t * FPS)) % N
    return 0.22 * BOIL[i // 4]

JOB = np.array(Image.open('sign_job.png').convert('RGB')).astype(np.float32)
JOBC = JOB * SIGN[..., None]
JOBT = np.load('job_pink.npy').astype(np.float32)                    # GET A (pink) lights up like NOW does
# where his body faces the sign: weight his pixels by how far right they are (the sign is to his right)
FACING = GUY * np.clip((xx - 250) / 650, 0, 1) ** 1.3 * np.clip(1 - (yy - 250) / 900, 0.25, 1)
GLOW_BG = cv2.GaussianBlur(SIGN, (0, 0), 55)

# schedule: NOW HIRING / GET A JOB! alternating, with a glitch cut at each change (whole loop starts and ends on NOW)
CUTS = [0.55, 1.75, 2.95, 4.15, 5.35, 6.55, 7.75, 8.95]                # face flips at each cut (even count)
def face(t):
    """0 = NOW HIRING, 1 = GET A JOB!; during a cut it stutters between the two"""
    n = sum(1 for c in CUTS if t >= c + 0.12); f = n % 2
    for c in CUTS:
        u = t - c
        if 0 <= u < 0.12:
            i = int(u * FPS)
            prev = sum(1 for c2 in CUTS if c2 < c) % 2
            return prev if i % 2 == 0 else 1 - prev
    return f
fl = np.random.default_rng(5).normal(0, 1, N)
fl = np.convolve(np.r_[fl[-3:], fl, fl[:3]], np.ones(4) / 4, 'same')[3:-3]   # smooth-ish, periodic
def brightness(t):
    """screen brightness: base hum + flicker + a flash at each cut and at the very start"""
    i = int(round(t * FPS)) % N
    k = 0.55 + 0.12 * fl[i]
    for c in [0.10] + CUTS:
        u = t - c
        if 0 <= u < 0.35: k += 0.6 * math.exp(-u / 0.10)
    return max(0.2, k)

def frame(t):
    M = cv2.getRotationMatrix2D(F, boil(t), 1.0)
    f = cv2.warpAffine(plate, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = f * (1 - SHADOW[..., None]) + plate * SHADOW[..., None]
    k = brightness(t)
    red = np.array([1.0, 0.25, 0.22], np.float32)
    f = 255 - (255 - f) * (1 - np.clip(0.35 * k * GLOW_BG, 0, 1)[..., None] * red)        # red spill on the wall
    gw = np.clip(0.75 * k * FACING, 0, 0.85)[..., None]                                 # reflected glow on him
    lit = GUYC * (1 - 0.55 * gw * np.array([0.0, 1.0, 1.0], np.float32))                # warm it toward red ...
    lit = lit + (255 * GUY[..., None] - lit) * gw * 0.45 * red                              # ... and lift it
    f = f * (1 - GUY[..., None]) + lit
    fc = face(t)
    sc_ = SIGNC if fc == 0 else JOBC
    lt = LETTERS if fc == 0 else JOBT * SIGN
    f = f * (1 - SIGN[..., None]) + sc_
    glow = cv2.GaussianBlur(lt, (0, 0), 9) * 0.9 * k
    f = 255 - (255 - f) * (1 - np.clip(0.75 * lt * k + glow, 0, 1)[..., None] * np.array([1, 0.9, 0.9], np.float32))
    f = 255 - (255 - f) * (1 - (0.18 * k * SIGN)[..., None] * red)                       # the whole screen lifts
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
