"""Measles/RFK art: RFK Jr. shakes on the bar, his right hand lets go at 2.2s so he swings crooked from his left
hand, then at 3.6s that hand slips too and he drops out of the bottom of the frame. The bar stays empty while the
measles spots swell and sprout satellites (twice per loop); over the last 0.8s he fades back onto the bar so the loop
restarts cleanly. He is one rigid cut-out (arms and hands included): only rotated and translated, never warped.
The plate behind him is interpolated row by row, and the bar is repainted where his hands covered it.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image
from rowfill import rowfill

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
BODY = np.array(Image.open('rfk_body.png')).astype(np.float32) / 255
SPOTS = np.array(Image.open('spots.png')).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
A = 55.0; GRIP, SHOULDER = 128.0, 255.0

# hands (the colour key dropped them where they touch the bar)
sat = art.max(2) - art.min(2); lum = art.mean(2)
hb = (((xx > 1300) & (xx < 1420)) | ((xx > 1600) & (xx < 1720))) & (yy > 40) & (yy < 185)
hand = cv2.morphologyEx(((sat < 40) & (lum > 55) & hb).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
hand = cv2.morphologyEx(hand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
BODY = np.maximum(BODY, cv2.GaussianBlur(hand.astype(np.float32), (0, 0), 0.9))
# plate: each row interpolated across the hole, then the bar repainted where his hands held it
hole = cv2.dilate((BODY > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8))
PLATE = rowfill(art, hole) + np.random.default_rng(2).standard_normal((H, W, 1)).astype(np.float32) * 10 * hole[..., None]
barc = 141 - 0.0934 * (xx - 1080)
BAR = np.clip(7.0 - np.abs(yy - barc), 0, 1) * (xx > 1030) * (xx < 1790)
barcol = np.median(art[(BAR > 0.9) & (hole == 0) & (xx > 1100)], 0)
BARH = (BAR * cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2))[..., None]
PLATE = PLATE * (1 - BARH) + barcol * BARH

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


GRIP_C = (1500.0, 100.0); LHAND = (1345.0, 110.0)
T_LET1, T_LET2, T_BACK = 2.2, 3.6, 9.2


def body_M(t):
    w = 2 * math.pi * t / P
    amp = 0.6 + 0.4 * min(t / 2.2, 1.0)
    jit = (1.3 * math.sin(37 * w) + 0.6 * math.sin(59 * w + 0.7)) * amp
    jy = 2.0 * math.sin(53 * w + 0.4) * amp
    if t < T_LET1:                                   # shaking, both hands on
        M = cv2.getRotationMatrix2D(GRIP_C, jit, 1.0); M[1, 2] += jy; return M
    u = t - T_LET1                                   # right hand lets go: swings crooked about the left hand
    ang = -24 * (1 - math.exp(-u / 0.22) * math.cos(8.5 * u)) + jit * 0.7
    fall = 0.0
    if t > T_LET2:                                   # left hand lets go: drops out of frame
        v = t - T_LET2; fall = 0.5 * 4600 * v * v; ang -= 22 * min(v / 0.6, 1.0)
    M = cv2.getRotationMatrix2D(LHAND, ang, 1.0); M[1, 2] += fall + jy * 0.5
    return M


def frame(t):
    t = t % P
    e = 0.5 - 0.5 * math.cos(2 * math.pi * 2 * t / P)
    sa = (spot_alpha(e) * (1 - BODY))[..., None]
    f = PLATE * (1 - sa * 0.55) + (PLATE * RED / 255) * sa * 0.55
    if T_LET2 + 0.9 < t < T_BACK: return f            # gone
    op = ease((t - T_BACK) / 0.8) if t >= T_BACK else 1.0   # fades back onto the bar to restart the loop
    M = body_M(t if t < T_BACK else t - P)
    bi = cv2.warpAffine(art * BODY[..., None], M, (W, H), flags=cv2.INTER_LINEAR)
    ba = cv2.warpAffine(BODY, M, (W, H), flags=cv2.INTER_LINEAR)[..., None] * op
    return f * (1 - ba) + bi * op


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 2.6, 3.9, 9.6, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean(), 'spots', len(SP))
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ms_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
