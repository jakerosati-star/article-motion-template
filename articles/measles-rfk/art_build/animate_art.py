"""Measles/RFK art: RFK Jr. does a pull-up rep at 0s and again at 5s (lowers ~55px and pulls back up over 1.6s).
His hands stay on the bar; head, torso and legs move as one rigid piece, and only the arms (between grip and shoulders)
stretch to follow. The measles spots on the background swell, darken and sprout satellite spots twice per loop.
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

hole = cv2.dilate((BODY > 0.02).astype(np.uint8), np.ones((13, 13), np.uint8)); valid = 1 - hole.astype(np.float32)
v = cv2.GaussianBlur(valid, (0, 0), 22)
low = cv2.GaussianBlur(art * valid[..., None], (0, 0), 22) / np.maximum(v, 1e-4)[..., None]
donor = (art - cv2.GaussianBlur(art, (0, 0), 3))[380:560, 700:900]
tile = np.concatenate([donor, donor[:, ::-1]], 1); tile = np.concatenate([tile, tile[::-1]], 0)
grain = np.tile(tile, (math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1]), 1))[:H, :W]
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


def drop(t):
    for t0 in (0.0, 5.0):
        u = (t - t0) / 1.6
        if 0 <= u < 1: return A * math.sin(math.pi * u) ** 2
    return 0.0


def frame(t):
    t = t % P
    e = 0.5 - 0.5 * math.cos(2 * math.pi * 2 * t / P)
    sa = (spot_alpha(e) * (1 - BODY))[..., None]
    bg = PLATE * (1 - sa * 0.55) + (PLATE * RED / 255) * sa * 0.55
    dpx = drop(t)
    # inverse map: source y for each output y (rigid below the shoulders, linear stretch through the arms)
    def disp(y): return dpx * np.clip((y - GRIP) / (SHOULDER - GRIP), 0, 1)
    sy = yy - disp(yy - disp(yy))
    body = cv2.remap(art, xx, sy, cv2.INTER_LINEAR)
    bm = cv2.remap(BODY, xx, sy, cv2.INTER_LINEAR)[..., None]
    return bg * (1 - bm) + body * bm


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.8, 2.5, 3.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean(), 'spots', len(SP))
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ms_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
