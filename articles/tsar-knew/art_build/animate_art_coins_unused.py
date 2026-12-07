"""If Only the Tsar Knew art (coin rain version; the turning-eye version is animate_art_eye.py): gold coins rain down
over Trump from the first frame, spinning as they fall. The Nvidia eye behind Trump slowly turns (a few degrees each way, about its centre behind
his head) while he stays still; a gleam runs across the gold epaulettes and then the medal ribbons at 0.1s and again at
5s. Slow push-in. Seamless 10s loop.
Trump (head from the person matte, uniform and cape traced) is drawn over the turning background; the background
hidden behind him is filled in polar coordinates around the eye's centre (each ring continues around), so the logo's
bands carry on behind him when they turn. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
FG = np.load('fg2.npy').astype(np.float32)
FG = cv2.GaussianBlur(FG, (0, 0), 0.8)
C = (1050.0, 250.0); R = 1700.0

# ---- the background, continued behind him -------------------------------------------------------------------------
# a few degrees of turn only ever uncovers a strip along his outline (< ~70px), so only that band is rebuilt: an
# inpaint at half resolution (the logo is flat bands of colour) plus the paper speckle copied from nearby background
hole = cv2.dilate((FG > 0.02).astype(np.uint8), np.ones((7, 7), np.uint8))
inner = cv2.erode(hole, np.ones((181, 181), np.uint8))           # deeper than this is never uncovered
band = (hole & (1 - inner)).astype(np.uint8)
work = art.copy(); work[inner > 0] = 0
S2 = 2
sm = cv2.resize(np.clip(work, 0, 255).astype(np.uint8), (W // S2, H // S2), interpolation=cv2.INTER_AREA)
hm = cv2.resize(hole, (W // S2, H // S2), interpolation=cv2.INTER_NEAREST)
filled = cv2.resize(cv2.inpaint(sm, cv2.dilate(hm, np.ones((3, 3), np.uint8)) * 255, 12, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
grain = art - cv2.GaussianBlur(art, (0, 0), 3)
grain = np.roll(grain, -160, 1)                                   # speckle from the background just left of him
plate = np.where(hole[..., None] > 0, filled + grain * 0.8, art)
BG = plate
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

# ---- gold coins ----------------------------------------------------------------------------------------------------
rng = np.random.default_rng(21)
NC = 30
K_X = rng.uniform(-30, W + 30, NC); K_PH = rng.uniform(0, 1, NC); K_N = rng.integers(1, 3, NC)    # falls per loop
K_R = rng.uniform(34, 62, NC); K_SP = rng.integers(3, 8, NC) * np.where(rng.random(NC) < 0.5, -1, 1)
K_TILT = rng.uniform(-35, 35, NC); K_DR = rng.uniform(-40, 40, NC)
order = np.argsort(K_R)                                         # small (far) coins drawn first
import sys as _sys; _sys.path.insert(0, '../../..')
from render_card import font as _font
_COIN = {}
def _face(R2):
    """the flat (unrotated) coin face at 2x: metallic gold, ridged rim, embossed $ (cached per size)"""
    if R2 in _COIN: return _COIN[R2]
    size = 2 * R2
    yy_, xx_ = np.mgrid[0:size, 0:size].astype(np.float32); c = R2 - 0.5
    rr = np.hypot(xx_ - c, yy_ - c); ang = np.arctan2(yy_ - c, xx_ - c)
    inside = rr <= R2
    # flat metal: a smooth diagonal sheen (light band) rather than a round 3D highlight
    d = ((xx_ - c) + (yy_ - c)) / (2 * R2)
    sheen = np.exp(-((d + 0.25) / 0.18) ** 2) * 0.55
    base = np.stack([np.full_like(d, 222), np.full_like(d, 168), np.full_like(d, 48)], -1)
    col = base * (0.86 - 0.18 * d)[..., None]
    col = col + (np.array([255, 246, 200]) - col) * sheen[..., None]
    # ridged rim (reeding) and a raised border ring
    rim = (rr > R2 * 0.86) & inside
    ridge = 0.8 + 0.2 * np.cos(ang * 48)
    col[rim] = col[rim] * ridge[rim][..., None] * 0.9
    ring = (rr > R2 * 0.78) & (rr <= R2 * 0.82)
    col[ring] = col[ring] * 0.72
    im = Image.fromarray(np.clip(np.dstack([col, inside * 255.0]), 0, 255).astype(np.uint8), 'RGBA')
    # embossed $: a dark copy offset down-right under a light copy (a struck relief)
    f = _font(800, 75, int(R2 * 1.25))
    for (ox, oy, colr) in ((3, 3, (120, 78, 12, 200)), (-1, -1, (255, 236, 160, 220)), (0, 0, (205, 150, 40, 255))):
        t = Image.new('RGBA', (size, size), (0, 0, 0, 0)); ImageDraw.Draw(t).text((R2 + ox, R2 + oy), '$', font=f, fill=colr, anchor='mm')
        im.alpha_composite(t)
    _COIN[R2] = im
    return im

def coin_sprite(rad, sx, tilt):
    """the coin face squashed horizontally by sx as it spins, with its edge (a band of reeded metal) showing as it
    turns edge-on; then tilted"""
    s2 = 2; R2 = int(rad * s2)
    face = _face(R2)
    w = max(2, int(round(2 * R2 * abs(sx))))
    thick = int(round(R2 * 0.22 * (1 - abs(sx)))) + 2
    size = 2 * R2 + 2 * thick + 8
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    edge = Image.new('RGBA', (w + thick, 2 * R2), (0, 0, 0, 0))
    m = Image.new('L', (w + thick, 2 * R2), 0); ImageDraw.Draw(m).ellipse([0, 0, w + thick - 1, 2 * R2 - 1], fill=255)
    stripes = np.zeros((2 * R2, w + thick, 4), np.uint8); yy_ = np.arange(2 * R2)[:, None]
    shade = (150 + 40 * (np.sin(yy_ / 2.2) > 0)).astype(np.uint8)
    stripes[..., 0] = shade; stripes[..., 1] = (shade * 0.72).astype(np.uint8); stripes[..., 2] = (shade * 0.2).astype(np.uint8); stripes[..., 3] = 255
    edge = Image.fromarray(stripes, 'RGBA'); edge.putalpha(m)
    sq = face.resize((w, 2 * R2), Image.LANCZOS)
    if sx < 0: sq = sq.transpose(Image.FLIP_LEFT_RIGHT)
    if sx < 0:                                          # back of the coin: plain face, no $
        bk = _face(R2).copy(); bk = Image.new('RGBA', bk.size, (0, 0, 0, 0)); bk.alpha_composite(_face(R2))
    cx = size // 2
    im.alpha_composite(edge, (cx - w // 2 + (thick if sx >= 0 else -thick) // 2 - thick // 2, 4 + thick))
    im.alpha_composite(sq, (cx - w // 2, 4 + thick))
    return im.rotate(tilt, resample=Image.BICUBIC).resize((size // s2, size // s2), Image.LANCZOS)
def coins(t):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    for i in order:
        u = (t / P * K_N[i] + K_PH[i]) % 1
        y = -80 + u * (H + 160); x = K_X[i] + K_DR[i] * u
        sx = math.cos(TAU * K_SP[i] * u + i)
        spr = coin_sprite(K_R[i], sx, K_TILT[i] + 20 * math.sin(TAU * u + i))
        lay.alpha_composite(spr, (int(x - spr.width / 2), int(y - spr.height / 2)))
    a = np.asarray(lay).astype(np.float32)
    return a[..., :3], a[..., 3:] / 255

def frame(t):
    ang = 3.0 * math.sin(TAU * t / P)                           # one slow turn each way per loop
    M = cv2.getRotationMatrix2D(C, ang, 1.0)
    bg = cv2.warpAffine(BG, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    f = bg * (1 - FG[..., None]) + FGC
    gl = gleam(t)
    f = f + (255 - f) * np.clip(0.8 * gl, 0, 1)[..., None] * np.array([1, 0.96, 0.85], np.float32)
    cc, ca = coins(t)
    sh = cv2.GaussianBlur(np.roll(np.roll(ca[..., 0], 10, 0), 6, 1), (0, 0), 6) * 0.35       # soft shadow on him
    f = f * (1 - sh[..., None])
    f = f * (1 - ca) + cc * ca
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
