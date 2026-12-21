"""Measles/RFK art: RFK Jr. can't do the pull-up: he slips ~45px in the first half second, then shakes, trembles
and swings while repeatedly failing to haul himself back up, finally making it at the end of the loop. His hands stay
on the bar; head, torso and legs move as one rigid piece, and only the arms (between grip and shoulders) stretch. The measles spots on the background swell, darken and sprout satellite spots twice per loop.
Body matte = desaturated pixels near RFK (colour key) limited to the u2net body + arms zone.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
BODY = np.array(Image.open('rfk_body.png')).astype(np.float32) / 255
SPOTS = np.array(Image.open('spots.png')).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
A = 55.0; GRIP, SHOULDER = 128.0, 255.0

hole = cv2.dilate((BODY > 0.02).astype(np.uint8), np.ones((13, 13), np.uint8))
valid = 1 - cv2.dilate(hole, np.ones((21, 21), np.uint8)).astype(np.float32)   # keep his edge fringe out of the fill
v = cv2.GaussianBlur(valid, (0, 0), 30)
low = cv2.GaussianBlur(art * valid[..., None], (0, 0), 30) / np.maximum(v, 1e-4)[..., None]
grain = np.random.default_rng(2).standard_normal((H, W, 1)).astype(np.float32) * 10        # paper grain
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
PLATE = art * (1 - hs) + (low + grain) * hs

# measles spots: centroids of the round red blotches, redrawn as soft blobs that swell and sprout satellites
n, lab, st, cen = cv2.connectedComponentsWithStats((SPOTS > 0.5).astype(np.uint8))
rng = np.random.default_rng(11)
SP = []
for i in range(1, n):
    r0 = math.sqrt(st[i, 4] / math.pi)
    sats = [(rng.uniform(0, 2 * math.pi), rng.uniform(1.8, 2.8), rng.uniform(0.35, 0.6)) for _ in range(int(rng.integers(1, 4)))]
    SP.append((cen[i][0], cen[i][1], max(r0, 5.0), rng.uniform(-0.6, 0.6), sats))
RED = np.float32([150, 20, 45])


def spot_alpha(e):
    L = np.zeros((H, W), np.float32)
    for cx, cy, r0, lag, sats in SP:
        ee = min(max(e + 0.15 * lag, 0), 1)
        blobs = [(cx, cy, r0 * (1 + 0.55 * ee), 0.35 + 0.5 * ee)]
        for ang, dist, sr in sats:
            s = min(max((ee - 0.35) / 0.5, 0), 1)
            if s > 0: blobs.append((cx + math.cos(ang) * r0 * dist * (0.7 + 0.3 * s), cy + math.sin(ang) * r0 * dist * (0.7 + 0.3 * s), r0 * sr * s, 0.75 * s))
        for bx, by, br, op in blobs:
            R = int(br * 2.2) + 2; x0, x1, y0, y1 = max(int(bx) - R, 0), min(int(bx) + R + 1, W), max(int(by) - R, 0), min(int(by) + R + 1, H)
            if x1 <= x0 or y1 <= y0: continue
            d = np.hypot(xx[y0:y1, x0:x1] - bx, yy[y0:y1, x0:x1] - by)
            L[y0:y1, x0:x1] = np.maximum(L[y0:y1, x0:x1], op * np.clip((br - d) / (0.45 * br) + 0.5, 0, 1) ** 1.5)
    return L


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


KEYS = [(0, 0), (0.5, 42), (1.6, 22), (2.4, 46), (4.2, 18), (5.0, 48), (6.8, 20), (7.6, 44), (9.0, 30), (10, 0)]
C = np.float32([1510, 125])                      # between his hands on the bar


def sag(t):                                      # slips, then keeps failing to pull back up; makes it at the very end
    for (t0, v0), (t1, v1) in zip(KEYS, KEYS[1:]):
        if t0 <= t <= t1: return v0 + (v1 - v0) * (0.5 - 0.5 * math.cos(math.pi * (t - t0) / (t1 - t0)))
    return 0.0


def body_xform(t):
    w = 2 * math.pi * t / P
    strain = min(sag(t) / 30, 1.0)               # shakes harder while he is straining low
    tx = (3.5 * math.sin(47 * w) + 2.0 * math.sin(71 * w + 1.0)) * (0.4 + 0.6 * strain)
    ty = 2.0 * math.sin(53 * w + 0.5) * (0.4 + 0.6 * strain)
    ang = math.radians(2.2 * math.sin(7 * w) + 0.8 * math.sin(23 * w + 0.4))
    return ang, tx, sag(t) + ty


def frame(t):
    t = t % P
    e = 0.5 - 0.5 * math.cos(2 * math.pi * 2 * t / P)
    sa = (spot_alpha(e) * (1 - BODY))[..., None]
    bg = PLATE * (1 - sa * 0.55) + (PLATE * RED / 255) * sa * 0.55
    ang, tx, ty = body_xform(t)
    ca, sn = math.cos(ang), math.sin(ang)
    def disp(px, py):                            # rigid swing + shake below the shoulders, blended through the arms
        wgt = np.clip((py - GRIP) / (SHOULDER - GRIP), 0, 1)
        qx = ca * (px - C[0]) - sn * (py - C[1]) + C[0] + tx
        qy = sn * (px - C[0]) + ca * (py - C[1]) + C[1] + ty
        return wgt * (qx - px), wgt * (qy - py)
    sx, sy = xx, yy
    for _ in range(3):                           # fixed-point inverse: source p with p + d(p) = output
        dx, dy = disp(sx, sy); sx, sy = xx - dx, yy - dy
    body = cv2.remap(art, sx, sy, cv2.INTER_LINEAR)
    bm = cv2.remap(BODY, sx, sy, cv2.INTER_LINEAR)[..., None]
    return bg * (1 - bm) + body * bm


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.5, 2.4, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean(), 'spots', len(SP))
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ms_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
