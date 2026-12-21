"""HR-ification of Evil art: the Dilley sign's "POP 3274" acts as a counter that keeps ticking up all loop (odometer
roll per digit, first tick at 0.15s), then rolls back to 3274 in the last half second so the loop restarts cleanly.
Only the sign's own 2/3/4/7 glyphs are used (cut from the art), so the typeface matches exactly. The radio's red LED
blinks like a REC light, light snow falls in front of the scene, and the whole frame does a slow rigid push-in.
Nothing about the person is warped. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rng = np.random.default_rng(11)

# ---- sign digits -------------------------------------------------------------------------------------------------
Y0, Y1 = 441, 522                                   # counter window (rows)
GLY = {'3': (1621, 1652), '2': (1670, 1702), '7': (1715, 1749), '4': (1763, 1800)}
SLOT = [1636.5, 1686.0, 1732.0, 1781.5]             # slot centres of 3 2 7 4
WIN = art[Y0:Y1].copy()
wa = np.clip((WIN.min(2) - 70) / 100, 0, 1)
glyph = {}
for d, (a, b) in GLY.items():
    x0, x1 = a - 5, b + 6
    glyph[d] = (WIN[:, x0:x1].copy(), wa[:, x0:x1].copy(), (a + b) / 2 - x0)

# plate: sign with the digits removed, re-grained with real sign texture
DM = np.zeros((H, W), np.uint8); DM[Y0:Y1, 1610:1812] = 1
DM &= cv2.dilate(((art.min(2) > 110)).astype(np.uint8), np.ones((7, 7), np.uint8))
plate = cv2.inpaint(art.astype(np.uint8), DM, 7, cv2.INPAINT_TELEA).astype(np.float32)
plate[Y0:Y1, 1606:1816] = cv2.GaussianBlur(plate[Y0:Y1, 1606:1816], (0, 0), 3)
src = art[Y0:Y1, 1815:1895]; res = src - cv2.GaussianBlur(src, (0, 0), 3)
tile = np.concatenate([res, res[:, ::-1], res, res[:, ::-1]], 1)[:, :210]
plate[Y0:Y1, 1606:1816] += tile
base = art.copy()
base[Y0:Y1, 1606:1816] = plate[Y0:Y1, 1606:1816]
WMASK = cv2.GaussianBlur(np.pad(np.ones((Y1 - Y0 - 6, 204), np.float32), 3), (0, 0), 1.5)   # soft window edge

# number sequence: ascending numbers using only the sign's glyphs
seq = [n for n in range(3274, 3400) if set(str(n)) <= set('2347')][:17]
TICK0, DT = 0.15, 0.55
RET0, RET1 = 9.45, 9.85


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def digits_at(t):
    """per slot: (old digit, new digit, progress, direction)"""
    if t >= RET0:
        s = ease((t - RET0) / (RET1 - RET0))
        return [(o, n, s, -1) for o, n in zip(str(seq[-1]), str(seq[0]))]
    i = int(max(0, (t - TICK0) // DT + 1)) if t >= TICK0 else 0
    i = min(i, len(seq) - 1)
    s = ease((t - (TICK0 + (i - 1) * DT)) / 0.2) if i > 0 else 1.0
    prev = str(seq[max(i - 1, 0)]); cur = str(seq[i])
    return [(o, n, s, 1) for o, n in zip(prev, cur)]


def paint_glyph(win, d, cx, dy):
    g, al, gc = glyph[d]
    h, w = al.shape
    x0 = int(round(cx - 1606 - gc)); dy = int(round(dy))
    ys0, ys1 = max(0, dy), min(h, h + dy)
    if ys1 <= ys0: return
    sl = (slice(ys0, ys1), slice(x0, x0 + w))
    gs = (slice(ys0 - dy, ys1 - dy), slice(0, w))
    A = al[gs][..., None]
    win[sl] = win[sl] * (1 - A) + g[gs] * A


def counter(t):
    win = plate[Y0:Y1, 1606:1816].copy()
    hh = Y1 - Y0
    for k, (o, n, s, dr) in enumerate(digits_at(t)):
        if o == n or s >= 1:
            paint_glyph(win, n, SLOT[k], 0)
        else:
            paint_glyph(win, o, SLOT[k], -dr * s * hh)
            paint_glyph(win, n, SLOT[k], dr * (1 - s) * hh)
    return win


# ---- radio LED ---------------------------------------------------------------------------------------------------
LX, LY = 925.5, 338.0
LD = np.hypot(xx - LX, yy - LY)
LEDM = np.clip((9 - LD) / 3, 0, 1)
HALO = np.exp(-(LD / 16) ** 2) * 0.9 + np.exp(-(LD / 45) ** 2) * 0.25


def led(t):
    ph = (t % 1.0)
    on = ease(ph / 0.08) * (1 - ease((ph - 0.55) / 0.12))
    return on


# ---- snow --------------------------------------------------------------------------------------------------------
NF = 130
FL = []
for i in range(NF):
    z = rng.random()                                        # depth: 0 far, 1 near
    FL.append(dict(x=rng.uniform(0, W), y=rng.uniform(0, H + 60), laps=1 + int(z > 0.55) + int(z > 0.9),
                   r=1.6 + 3.6 * z ** 1.6, a=0.7 + 0.3 * z, sw=rng.uniform(6, 22), m=int(rng.integers(1, 4)),
                   ph=rng.uniform(0, 6.28), blur=z > 0.85))


def snow(f, t):
    for fl in FL:
        y = (fl['y'] + fl['laps'] * (H + 60) * t / P) % (H + 60) - 30
        x = fl['x'] + fl['sw'] * math.sin(2 * math.pi * fl['m'] * t / P + fl['ph'])
        r = fl['r'] * (1.8 if fl['blur'] else 1.0)
        R = int(r * 3 + 3)
        x0, x1 = max(0, int(x) - R), min(W, int(x) + R + 1)
        y0, y1 = max(0, int(y) - R), min(H, int(y) + R + 1)
        if x1 <= x0 or y1 <= y0: continue
        d = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        a = (np.exp(-(d / r) ** 2) if fl['blur'] else np.clip(r + 0.5 - d, 0, 1)) * fl['a'] * (0.6 if fl['blur'] else 1)
        f[y0:y1, x0:x1] = f[y0:y1, x0:x1] * (1 - a[..., None]) + np.float32([250, 252, 255]) * a[..., None]
    return f


def frame(t):
    t = t % P
    f = base.copy()
    f[Y0:Y1, 1606:1816] = f[Y0:Y1, 1606:1816] * (1 - WMASK[..., None]) + counter(t) * WMASK[..., None]
    # LED: dim when off, bright with halo when on
    on = led(t)
    f = f * (1 - LEDM[..., None] * (1 - on) * 0.6)
    f = f + (HALO * on)[..., None] * np.float32([255, 60, 40]) * 0.55 + (LEDM * on)[..., None] * np.float32([70, 40, 30])
    # slow rigid push-in (cosine, returns at the seam)
    z = 1 + 0.03 * (0.5 - 0.5 * math.cos(2 * math.pi * t / P))
    M = cv2.getRotationMatrix2D((W * 0.47, H * 0.45), 0, z)
    f = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return snow(f, t)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        for t in map(float, sys.argv[1:]):
            Image.fromarray(np.clip(frame(t), 0, 255).astype(np.uint8)).save(f'/tmp/claude-0/s/060870965322/scratchpad/hr_{t:.2f}.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
    print('wrote ../art_loop.mp4', seq)
