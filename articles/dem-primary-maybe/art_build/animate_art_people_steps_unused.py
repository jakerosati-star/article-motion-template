"""2028 Dem primary 'stuck on maybe' art: Ossoff, AOC and Harris take turns starting toward the White House (a step to
the left, a beat, then drifting back to where they were): Ossoff at 0.10s, AOC at 0.9s, Harris at 1.7s, and again from
5.1s. The red circle behind them pulses gently. Slow push-in. Seamless 10s loop.
People: their grey pixels (the background is all colour) joined with the person matte, split into three by nearest
matte component. The halftone background they uncover is rebuilt by copying the dot pattern from whole grid periods
(58px) to the side, so the dots stay crisp and in register. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
sat = art.max(2) - art.min(2)

# ---- people masks ---------------------------------------------------------------------------------------------------
grey = np.load('grey.npy').astype(np.uint8)                           # grey pixels inside the people box, holes filled
matte = (np.load('people.npy').astype(np.float32) > 0.5).astype(np.uint8)
BAND = (yy >= 683) & (yy <= 780)                                        # the translucent white band crossing their legs
m = np.where(BAND, grey * cv2.dilate(matte, np.ones((9, 9), np.uint8)), np.maximum(grey, matte))
m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
ff = np.pad(1 - m, 1, constant_values=1).astype(np.uint8); mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(ff, mk, (0, 0), 0); m = np.maximum(m, ff[1:-1, 1:-1])
# anything near them that is not one of the background colours (red, blue, white dots) is them too: faces, hands
_r, _g, _b = art[..., 0], art[..., 1], art[..., 2]
_bgcol = ((_r - _g > 120) & (_r - _b > 80)) | (_b - _r > 60) | (art.min(2) > 222)
_near = cv2.dilate(m, np.ones((31, 31), np.uint8)).astype(bool)
_extra = (~_bgcol & _near & ~BAND).astype(np.uint8)
_extra = cv2.morphologyEx(_extra, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
_n, _l, _s, _ = cv2.connectedComponentsWithStats(_extra, 8)           # halftone dot edges are small rings: drop them
_extra = np.isin(_l, [i for i in range(1, _n) if _s[i, 4] > 250]).astype(np.uint8)
m = np.maximum(m, _extra)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
ff = np.pad(1 - m, 1, constant_values=1).astype(np.uint8); mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(ff, mk, (0, 0), 0); m = np.maximum(m, ff[1:-1, 1:-1])
# bright skin highlights (AOC's face, Ossoff's cuff and hand) read as white dots: take them inside hand-drawn areas
_poly = np.zeros((H, W), np.uint8)
cv2.ellipse(_poly, (1478, 345), (34, 46), 0, 0, 360, 1, -1)
cv2.fillPoly(_poly, [np.int32([(1345, 560), (1392, 560), (1392, 626), (1345, 626)])], 1)
_rb = ((_r - _g > 120) & (_r - _b > 80)) | (_b - _r > 60)
m = np.maximum(m, (_poly.astype(bool) & ~_rb).astype(np.uint8))
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
# stray dark bits of hands etc. the masks missed, near the people
_dark = ((sat < 45) & (art.mean(2) < 200) & ~BAND).astype(np.uint8) * cv2.dilate(m, np.ones((41, 41), np.uint8))
m = np.maximum(m, cv2.dilate(_dark, np.ones((3, 3), np.uint8)))
n, lab, st, _ = cv2.connectedComponentsWithStats(matte, 8)
comps = sorted([i for i in range(1, n) if st[i, 4] > 20000], key=lambda i: st[i, 0])  # Ossoff, AOC, Harris (left->right)
dists = np.stack([cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 5) for i in comps])
owner = np.argmin(dists, 0)
PEOPLE = []
for k in range(3):
    mk_ = (m * (owner == k)).astype(np.float32)
    PEOPLE.append(cv2.GaussianBlur(mk_, (0, 0), 0.7))
ALL = np.clip(sum(PEOPLE), 0, 1)

# ---- halftone plate -------------------------------------------------------------------------------------------------
PER = 58
hole = cv2.dilate((ALL > 0.01).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
# copy only from the same region (inside/outside the red circle x in/out of the white band), so the circle edge and
# the band stay where they are; near the circle edge the region boundary is drawn from the fitted circle
CIRC = np.hypot(xx - 1435.9, yy - 592.0) < 335.7
CLS = CIRC.astype(np.int8) * 2 + ((yy >= 683) & (yy <= 779)).astype(np.int8)
plate = art.copy(); todo = hole.copy()
for k in range(1, 20):
    for s in (k * PER, -k * PER):                                      # nearest side first, whole periods only
        src = np.roll(art, s, 1); sh = np.roll(hole, s, 1); sc = np.roll(CLS, s, 1)
        ok = todo & ~sh & (sc == CLS)
        if s > 0: ok[:, :s] = False
        else: ok[:, s:] = False
        plate[ok] = src[ok]; todo &= ~ok
    for s in (k * PER, -k * PER):                                      # then vertical whole periods
        src = np.roll(art, s, 0); sh = np.roll(hole, s, 0); sc = np.roll(CLS, s, 0)
        ok = todo & ~sh & (sc == CLS)
        if s > 0: ok[:s, :] = False
        else: ok[s:, :] = False
        plate[ok] = src[ok]; todo &= ~ok
    if not todo.any(): break
print('unfilled', int(todo.sum()))
if todo.any():
    plate = cv2.inpaint(np.clip(plate, 0, 255).astype(np.uint8), todo.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
# the white band: rebuild what is under it by copying from rows a grid period above/below, then lay the band back on
# with its opacity per column (measured where it crosses clean background, interpolated across the people)
BROWS = slice(683, 780)
BANDM = np.zeros((H, W), bool); BANDM[BROWS] = True
# what lies under the band: per pixel, the nearest whole-period copy (diagonal shifts too) from outside the band and
# outside the people, in the same circle region
under = np.zeros_like(art); need = BANDM.copy(); circ = CIRC
shifts = sorted({(i * PER, j * PER) for i in range(-4, 5) for j in range(-6, 7) if i != 0}, key=lambda d: abs(d[0]) + 0.6 * abs(d[1]))
for dy, dx in shifts:
    src = np.roll(art, (dy, dx), (0, 1)); bad = np.roll(hole | BANDM, (dy, dx), (0, 1)); sc = np.roll(circ, (dy, dx), (0, 1))
    ok = need & ~bad & (sc == circ)
    under[ok] = src[ok]; need &= ~ok
    if not need[BROWS].any(): break
print('band unfilled', int(need.sum()))
# band opacity per column, measured on clean columns
ab = art[BROWS]; ub = under[BROWS]; clean = ~hole[BROWS] & ~need[BROWS]
alpha_col = np.full(W, np.nan, np.float32)
for x in range(W):
    c_ = clean[:, x]
    if c_.sum() > 20:
        den = (255 - ub[c_, x]).mean()
        if den > 20: alpha_col[x] = np.clip((ab[c_, x] - ub[c_, x]).mean() / den, 0, 1)
ok = ~np.isnan(alpha_col); alpha_col = np.interp(np.arange(W), np.where(ok)[0], alpha_col[ok]).astype(np.float32)
alpha_col = cv2.GaussianBlur(alpha_col[None, :], (0, 0), 8)[0]
band_plate = ub * (1 - alpha_col[None, :, None]) + 255 * alpha_col[None, :, None]
hb = hole[BROWS]; pb = plate[BROWS]; pb[hb] = band_plate[hb]; plate[BROWS] = pb
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.8)[..., None]
plate = art * (1 - fe) + plate * fe
PC = [art * p[..., None] for p in PEOPLE]

# ---- red circle pulse ---------------------------------------------------------------------------------------------
RED = np.clip((art[..., 0] - art[..., 2] - 60) / 60, 0, 1) * (1 - cv2.dilate(ALL, np.ones((9, 9), np.uint8)))
RED = cv2.GaussianBlur(RED, (0, 0), 1.0)

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
STARTS = [(0.10, 5.10), (0.90, 5.90), (1.70, 6.70)]
def step(t, k):
    """leftward offset (px) and a small lift for person k: forward 0.55s, hold 0.45s, drift back 0.9s"""
    v = 0.0
    for t0 in STARTS[k]:
        u = t - t0
        if 0 <= u < 1.9: v = max(v, ease(u / 0.55) * (1 - ease((u - 1.0) / 0.9)))
    return 44 * v, 5 * math.sin(math.pi * min(1, max(0, (t - next((s for s in STARTS[k] if 0 <= t - s < 1.9), -9)) / 0.55))) if v > 0 else 0.0

def frame(t):
    pulse = 0.5 - 0.5 * math.cos(TAU * t / 2.5)                      # 4 beats per loop
    f = plate.copy() if any(step(t, k)[0] > 0.01 for k in range(3)) else art.copy()
    f = f * (1 - (0.10 * pulse * RED)[..., None]) + np.array([255, 40, 90], np.float32) * (0.10 * pulse * RED)[..., None]
    moving = any(step(t, k)[0] > 0.01 for k in range(3))
    if moving:
        for k in (2, 1, 0):                                            # Harris at the back, Ossoff in front
            dx, lift = step(t, k)
            M = np.float32([[1, 0, -dx], [0, 1, -lift]])
            a = cv2.warpAffine(PEOPLE[k], M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
            c = cv2.warpAffine(PC[k], M, (W, H), flags=cv2.INTER_LINEAR)
            f = f * (1 - a) + c
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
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
