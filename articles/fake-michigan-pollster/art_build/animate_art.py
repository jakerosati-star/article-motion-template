"""Fake Michigan pollster art: the white poll-chart lines draw on left to right in the first second (a bright pen head
leads the stroke), stay up, and fade off over the last 0.7s so the loop restarts cleanly. Light bands stream down the
blue code columns all loop (data "scrolling"), and the laptop's light flickers onto the hooded figure, with a cool screen glow flickering inside the hood. The hooded
figure itself never moves. Line mask = neutral near-white thin strokes outside the hood (blobs removed); the
undrawn state is the art with the lines inpainted. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
K = (cv2.imread('lines_mask.png', 0) > 0).astype(np.uint8)
HOOD = cv2.imread('people_u2.png', 0).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]

KD = cv2.dilate(K, np.ones((5, 5), np.uint8))
bare = cv2.inpaint(art.astype(np.uint8), KD, 5, cv2.INPAINT_TELEA).astype(np.float32)
rng = np.random.default_rng(5)
bare = bare + (rng.standard_normal((H, W, 1)) * 9).astype(np.float32) * KD[..., None]      # match the grain
LA = cv2.GaussianBlur(KD.astype(np.float32), (0, 0), 1.0)                                   # line alpha
HALO = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 6)

# code columns: cyan bar pixels outside the hood and laptop
LAP = ((xx > 605) & (xx < 1295) & (yy > 580) & (yy < 1012) & (art.mean(2) > 120)).astype(np.float32)
LAP = cv2.GaussianBlur(cv2.morphologyEx(LAP, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), (0, 0), 1.5)
CODE = np.clip((b - r - 45) / 40, 0, 1) * np.clip((b - 120) / 60, 0, 1) * (1 - cv2.dilate(HOOD, np.ones((9, 9), np.uint8))) * (yy < 955)
CW = 34; NC = W // CW + 1
COLS = [(int(rng.integers(1, 3)), rng.random(), rng.uniform(0.5, 1.0)) for _ in range(NC)]
HB = (xx > 740) & (xx < 1200) & (yy > 170) & (yy < 520)
FACEM = cv2.GaussianBlur(((cv2.GaussianBlur(art.mean(2), (0, 0), 4) < 45) & HB & (HOOD > 0.5)).astype(np.float32), (0, 0), 14)
FACEM = FACEM * np.clip((yy - 190) / 300, 0, 1) ** 0.8                                     # lit from the screen below
GLOW = cv2.GaussianBlur(LAP, (0, 0), 45)[..., None] * np.float32([215, 232, 255])


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def flick(t):
    w = 2 * math.pi * t / P
    v = 0.5 + 0.22 * math.sin(9 * w + 0.3) + 0.15 * math.sin(17 * w + 2.1) + 0.1 * math.sin(31 * w)
    for t0 in (0.45, 2.9, 3.05, 6.4, 8.2):
        v -= 0.45 * math.exp(-((t - t0) / 0.04) ** 2)
    return max(v, 0.0)


def frame(t):
    t = t % P
    f = bare.copy()
    # data streams
    band = np.zeros((H, W), np.float32)
    for j, (n, ph, amp) in enumerate(COLS):
        yc = -250 + ((n * t / P + ph) % 1.0) * (H + 500)
        d = yy[:, 0] - yc
        prof = np.where(d > 0, np.exp(-(d / 18) ** 2), np.exp(d / 190)) * amp
        band[:, j * CW:(j + 1) * CW] = prof[:, None]
    f = f + (CODE * band)[..., None] * np.float32([70, 120, 120])
    # lines: draw on 0.1-1.1s, fade 9.3-10s
    xs = -60 + 2040 * ease((t - 0.1) / 1.0)
    rev = np.clip((xs - xx) / 30, 0, 1) * (1 - ease((t - 9.3) / 0.7))
    a = (LA * rev)[..., None]
    f = f * (1 - a) + art * a
    if 0.1 <= t <= 1.15:
        head = np.exp(-((xx - xs) / 45) ** 2) * math.sin(math.pi * min((t - 0.1) / 1.05, 1))
        f = 255 - (255 - f) * (1 - (np.clip(HALO * 2.2, 0, 1) * head)[..., None] * 0.9)
    # laptop light
    fl = flick(t)
    f = f * (1 + 0.05 * (fl - 0.5) * LAP[..., None])
    f = f + GLOW * (0.10 + 0.22 * fl) * (1 - LAP[..., None]) * 0.6
    f = f + (FACEM * (0.18 + 0.55 * fl))[..., None] * np.float32([95, 135, 190])      # screen glow inside the hood
    return f


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.6, 1.5, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'fp_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
