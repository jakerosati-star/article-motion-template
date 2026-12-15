"""Tucker / mystery office art: stop-motion paper collage. The hand-and-magnifier cut-out glides and swings so the
lens lands on Tucker (inside the first second), searches a beat, and drifts home; it repeats at 5s. While the lens
is over the group, it shows them enlarged 1.35x (white paper lens elsewhere). When the lens lands, the group cut-out
jolts up like startled paper (shadow lengthens) and settles. Cut-outs are moved rigidly, never warped.
Masks: colour threshold (not-yellow) per cut-out; drop shadow re-drawn at the measured (7,7) offset.
Run from art_build/. Writes ../art_loop.mp4 (arg 9x16: ../art_loop_9x16.mp4, shifted 150px left)"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
HAND = np.array(Image.open('hand_mask.png')) > 0
GRP = np.array(Image.open('group_mask.png')) > 0
LENS = np.array(Image.open('lens_mask.png')) > 0
soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.9)
SH_OFF = np.float32([7, 7]); SH_COL = np.float32([0.71, 0.71, 0.71]); SH_ADD = np.float32([0, 0, 14])

# ---- clean yellow plate: low frequency from inpaint, crumple detail tiled from a clean yellow donor patch
hole = cv2.dilate((HAND | GRP).astype(np.uint8), np.ones((5, 5), np.uint8))
hole = cv2.dilate(hole | np.roll(np.roll(hole, 7, 0), 7, 1), np.ones((9, 9), np.uint8))
def nblur(img, valid, sg):
    v = cv2.GaussianBlur(valid, (0, 0), sg)
    return cv2.GaussianBlur(img * valid[..., None], (0, 0), sg) / np.maximum(v, 1e-4)[..., None]
valid = (1 - hole).astype(np.float32)
low = nblur(art, valid, 10)
lowi = nblur(art, valid, 60)
det = (art - low) * valid[..., None]
donor = det[20:400, 1260:1900]
tile = np.concatenate([donor, donor[:, ::-1]], 1); tile = np.concatenate([tile, tile[::-1]], 0)
tile = np.tile(tile, (math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1]), 1))[:H, :W]
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
PLATE = art * (1 - hs) + (lowi + tile) * hs   # hs covers the hole and its edge

# ---- layers (premultiplied by soft alpha)
HA, GA = soft(HAND), soft(GRP)
L0 = np.float32([1012.3, 249.0]); L1 = np.float32([1385, 575]); ROT = -55.0   # lens home / over Tucker; swing degrees


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def pose(t):
    c = t % 5.0
    if c < 0.9: p = ease(c / 0.9)
    elif c < 2.8: p = 1.0
    elif c < 3.8: p = 1 - ease((c - 2.8) / 1.0)
    else: p = 0.0
    wob = np.float32([0, 0])
    if 0.9 <= c < 2.8:
        s = (c - 0.9) / 1.9; env = math.sin(math.pi * s)
        wob = np.float32([14 * math.sin(2 * math.pi * s), 9 * math.sin(4 * math.pi * s)]) * env
    return p, wob


def hand_M(t):
    p, wob = pose(t)
    M = cv2.getRotationMatrix2D((float(L0[0]), float(L0[1])), ROT * p, 1.0)
    M[:, 2] += (L1 - L0) * p + wob
    return M


def jolt(t):
    """group lift (px, upward) after the lens lands at 0.9s / 5.9s: quick pop, damped settle"""
    c = (t % 5.0) - 0.82
    if c < 0 or c > 1.2: return 0.0
    return 16 * math.exp(-4.2 * c) * math.sin(math.pi * min(c / 0.12, 1) / 2) * abs(math.cos(9 * c)) if c > 0.12 else 16 * math.sin(math.pi * c / 0.24)


def warp(img, M, interp=cv2.INTER_LINEAR):
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def shadow_on(f, alpha, off):
    s = np.roll(np.roll(alpha, int(round(off[1])), 0), int(round(off[0])), 1) * (1 - alpha)
    return f * (1 - s[..., None]) + (f * SH_COL + SH_ADD) * s[..., None]


def frame(t):
    f = PLATE.copy()
    # group
    j = jolt(t); Mg = np.float32([[1, 0, 0], [0, 1, -j]])
    ga = warp(GA, Mg); gi = warp(art * GA[..., None], Mg)
    f = shadow_on(f, ga, SH_OFF + np.float32([j * 0.35, j * 0.55]))
    f = f * (1 - ga[..., None]) + gi
    scene = f.copy()
    # hand
    M = hand_M(t)
    ha = warp(HA, M); hi = warp(art * HA[..., None], M)
    f = shadow_on(f, ha, SH_OFF)
    f = f * (1 - ha[..., None]) + hi
    # lens: magnified group where the group lies beneath, white paper elsewhere
    la = warp(soft(cv2.erode(LENS.astype(np.uint8), np.ones((7, 7), np.uint8))), M)
    if la.max() > 0:
        lc = M[:, :2] @ L0 + M[:, 2]; z = 1.35
        Z = np.float32([[1 / z, 0, lc[0] * (1 - 1 / z)], [0, 1 / z, lc[1] * (1 - 1 / z)]])
        mag = cv2.warpAffine(scene, Z, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mga = cv2.warpAffine(ga, Z, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        k = (la * np.clip((mga - 0.6) / 0.4, 0, 1))[..., None]
        f = f * (1 - k) + mag * k
    return f


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.5, 0.95, 1.8, 3.3, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'tc_test.png')
        Image.fromarray(np.clip(PLATE, 0, 255).astype(np.uint8)).resize((960, 540)).save(S + 'tc_plate.png')
        sys.exit()
    SHIFT = 150 if len(sys.argv) > 1 and sys.argv[1] == '9x16' else 0   # 9x16: slide art left so the trio clears the right-side buttons
    out = '../art_loop_9x16.mp4' if SHIFT else '../art_loop.mp4'
    def shifted(f):
        if not SHIFT: return f
        return np.concatenate([f[:, SHIFT:], PLATE[:, W - SHIFT:][:, ::-1]], 1)
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(shifted(frame(i / FPS)), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
