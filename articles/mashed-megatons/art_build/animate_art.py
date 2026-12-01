"""Mashed Potatoes and Megatons art: the blast flares (a white-hot flash through the cloud and sky at 0.15s that
settles into a pulsing glow, again at 5.2s), embers and sparks stream up out of the
mushroom cloud and glowing smoke drifts up through it (overlays only: the photo is never warped; the people,
hands and table stay in front of them), and the diners catch the flash as
warm light. Slow push-in. Every overlay loops seamlessly (ember lifetimes divide the loop; smoke noise tiles).
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lum = art.mean(2)
def poly(pts):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.int32(pts)], 1); return m.astype(np.float32)
CLOUD = poly([(380, 300), (430, 120), (600, 40), (800, 30), (980, 120), (1060, 330), (1040, 480), (990, 560),
              (1000, 760), (1080, 840), (330, 840), (420, 700), (470, 520), (390, 440)])
KEEP = poly([(560, 400), (870, 400), (870, 720), (560, 720)]) + poly([(270, 850), (390, 690), (500, 560), (600, 515),
           (680, 530), (700, 630), (620, 700), (480, 830), (400, 890)])                     # hands, wishbone, her forearm
PEOPLE = np.load('people.npy').astype(np.float32)                         # person matte (cutout.py, keep all)
PROTECT = np.clip(cv2.dilate(np.maximum(PEOPLE, np.clip(KEEP, 0, 1)), np.ones((61, 61), np.uint8))
                  + np.clip((yy - 790) / 30, 0, 1), 0, 1)                 # people, hands, the table
PROTECT = np.clip(cv2.GaussianBlur(PROTECT, (0, 0), 20) * 1.6, 0, 1)
REGION = cv2.GaussianBlur(cv2.dilate(CLOUD, np.ones((121, 121), np.uint8)), (0, 0), 60)   # cloud + the sky around it
WARP = REGION * (1 - PROTECT)
BASE = (720.0, 820.0)
BRIGHT = np.clip((lum - 120) / 100, 0, 1) * cv2.GaussianBlur(CLOUD, (0, 0), 40)   # where the blast light is
SKY = cv2.GaussianBlur((art[..., 0] - np.maximum(art[..., 1], art[..., 2]) > 60).astype(np.float32), (0, 0), 6)
FACES = cv2.GaussianBlur(poly([(60, 280), (300, 280), (300, 600), (60, 600)]) + poly([(1190, 190), (1470, 190), (1470, 520), (1190, 520)]), (0, 0), 30)

rng = np.random.default_rng(4)
def noise(s):
    z = rng.random((H // s + 3, W // s + 3)).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(z, (W + 3 * s, H + 3 * s), interpolation=cv2.INTER_CUBIC)[s:s + H, s:s + W], (0, 0), s / 3)
def tnoise(s):                                                  # tiles vertically (period H), so it can scroll
    z = rng.random((H // s, W // s + 3)).astype(np.float32)
    big = cv2.resize(np.vstack([z, z, z]), (W + 3 * s, 3 * H), interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), s / 3, borderType=cv2.BORDER_REFLECT)
    return big[H:2 * H, s:s + W]
NX, NY = tnoise(135) - 0.5, tnoise(135) - 0.5
NX2, NY2 = tnoise(54) - 0.5, tnoise(54) - 0.5
def flash(t):
    v = 0.0
    for t0 in (0.15, 5.2):
        u = t - t0
        if 0 <= u < 1.6: v = max(v, (min(1, u / 0.06)) * math.exp(-u * 2.6))
    return v
def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def churn(t):                                                   # 0 at the loop point, up fast after the flash
    return ease(t / 0.8) * (1 - ease((t - 8.6) / 1.3))
def swell(t):
    return ease((t - 0.1) / 4.5) * (1 - ease((t - 7.4) / 2.5))

# --- overlays: rising embers and drifting glowing smoke; the photo itself is never warped -----------------------
OCC = np.clip(cv2.dilate(PEOPLE, np.ones((5, 5), np.uint8)) + np.clip((yy - 800) / 20, 0, 1), 0, 1)   # people + table in front
OCC = cv2.GaussianBlur(OCC, (0, 0), 1.5)
HANDZ = cv2.GaussianBlur(np.clip(KEEP, 0, 1), (0, 0), 30)                # overlays fade out softly around the hands
OCC = np.maximum(OCC, np.clip(HANDZ * 1.3, 0, 1))
# smoke lives in the sky around and above the cloud, not on the bright cap itself
SMOKE_M = cv2.GaussianBlur(cv2.dilate(CLOUD, np.ones((221, 221), np.uint8)), (0, 0), 50) \
          * (1 - 0.95 * cv2.GaussianBlur(cv2.erode(CLOUD, np.ones((61, 61), np.uint8)), (0, 0), 40)) * (1 - OCC)
S1, S2 = tnoise(135), tnoise(54)
LITZ = cv2.GaussianBlur(cv2.dilate(CLOUD, np.ones((81, 81), np.uint8)), (0, 0), 30)   # smoke close to the fireball glows
prng = np.random.default_rng(11)
NE = 150
E_L = P / prng.integers(3, 7, NE)                     # lifetimes divide the loop, so every ember loops cleanly
E_OFF = prng.random(NE) * E_L
E_X = prng.uniform(260, 1180, NE); E_Y = prng.uniform(120, 800, NE)
E_V = prng.uniform(70, 190, NE); E_WA = prng.uniform(6, 30, NE); E_SZ = prng.uniform(1.5, 3.6, NE)
E_FL = prng.integers(4, 11, NE)
SS = 2

def embers(t):
    c = np.zeros((H * SS // 2, W * SS // 2), np.float32)    # drawn at full res (SS/2 = 1); glow added after
    c = np.zeros((H, W), np.float32)
    for i in range(NE):
        age = (t + E_OFF[i]) % E_L[i]; u = age / E_L[i]
        x = E_X[i] + E_WA[i] * math.sin(TAU * u * 2 + i) + 40 * u * math.sin(i * 1.7)
        y = E_Y[i] - E_V[i] * age
        if y < -10: continue
        b = math.sin(math.pi * u) * (0.65 + 0.35 * math.sin(TAU * E_FL[i] * u + i))
        # a spark: a bright streak along its path (a short trail below it), with a hot head
        vx = (x - (E_X[i] + E_WA[i] * math.sin(TAU * max(0, u - 0.01) * 2 + i) + 40 * max(0, u - 0.01) * math.sin(i * 1.7)))
        tl = E_V[i] * 0.09
        cv2.line(c, (int(x * 4), int(y * 4)), (int((x - vx * 3) * 4), int((y + tl) * 4)), float(b * 0.7), max(1, int(E_SZ[i] * 2.2)), cv2.LINE_AA, 2)
        cv2.circle(c, (int(x * 4), int(y * 4)), int(E_SZ[i] * 3.2), float(b), -1, cv2.LINE_AA, 2)
    return c

def frame(t):
    sy = int(round((t / P) * H * 2)) % H; sy2 = int(round((t / P) * H * 4)) % H
    sm = 0.6 * np.roll(S1, -sy, 0) + 0.4 * np.roll(S2, -sy2, 0)
    sm = np.clip((sm - 0.42) / 0.2, 0, 1) ** 1.2 * SMOKE_M
    f = art * (1 - 0.35 * sm[..., None]) + np.array([45, 12, 10], np.float32) * 0.35 * sm[..., None]   # sooty smoke billows
    lit = np.clip((0.6 * np.roll(S1, -sy, 0) + 0.4 * np.roll(S2, -sy2, 0) - 0.55) / 0.15, 0, 1) * SMOKE_M * LITZ
    f = 255 - (255 - f) * (1 - (0.35 * lit)[..., None] * np.array([1.0, 0.6, 0.35], np.float32))      # lit by the blast
    em = embers(t)
    glow = cv2.GaussianBlur(em, (0, 0), 5) * 1.5
    em = em * (1 - OCC); glow = glow * (1 - OCC)
    f = 255 - (255 - f) * (1 - np.clip(glow, 0, 1)[..., None] * np.array([1.0, 0.55, 0.2], np.float32))
    f = f * (1 - np.clip(em, 0, 1)[..., None]) + np.array([255, 236, 190], np.float32) * np.clip(em, 0, 1)[..., None]
    fl = flash(t); pulse = 0.08 * (0.5 + 0.5 * math.sin(TAU * t / 1.7))
    g = np.clip((fl * 0.75 + pulse) * BRIGHT + fl * 0.25 * SKY, 0, 1)[..., None]
    f = 255 - (255 - f) * (1 - g * np.array([1.0, 0.92, 0.75], np.float32))     # white-hot light, screen blend
    warm = (fl * 0.22 * FACES)[..., None]
    f = 255 - (255 - f) * (1 - warm * np.array([1.0, 0.7, 0.4], np.float32))     # flash on the diners' faces
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * W * 0.45], [0, z, (1 - z) * H * 0.45]])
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
