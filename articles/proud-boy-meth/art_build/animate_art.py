"""Proud Boy meth art: the two men stay rigid and still; the crystal-and-pardon background behind them pushes in ~6-10%, turns ~3° and slides
with a slight turn over the first 1.2s (parallax against the men), keeps drifting slowly, then eases back over the last
2.5s so the loop is seamless. Star sparkles twinkle on the bright crystal facets from frame 0 (each sparkle's period
divides 10s). Men matte = max(u2net_human_seg, isnet) with the background gap under the raised arm removed.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
MEN = np.array(Image.open('men_matte.png')).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# background without the men: normalized blur + halftone grain under them
hole = cv2.dilate((MEN > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8)); valid = 1 - hole.astype(np.float32)
def nblur(img, sg):
    v = cv2.GaussianBlur(valid, (0, 0), sg); return cv2.GaussianBlur(img * valid[..., None], (0, 0), sg) / np.maximum(v, 1e-4)[..., None]
low = nblur(art, 40)
donor = (art - cv2.GaussianBlur(art, (0, 0), 4))[600:760, 1300:1560]
tile = np.concatenate([donor, donor[:, ::-1]], 1); tile = np.concatenate([tile, tile[::-1]], 0)
grain = np.tile(tile, (math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1]), 1))[:H, :W]
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
BG = art * (1 - hs) + (low + grain) * hs
FGI = art * MEN[..., None]
C = (960.0, 540.0)

# sparkle sites: bright local maxima on the background, away from the men
lum = cv2.GaussianBlur(art.mean(2), (0, 0), 5)
pk = (lum == cv2.dilate(lum, np.ones((41, 41), np.uint8))) & (lum > np.percentile(lum, 80)) & (cv2.dilate(hole, np.ones((61, 61), np.uint8)) == 0)
pts = np.argwhere(pk); rng = np.random.default_rng(7); rng.shuffle(pts); pts = pts[:50]
SP = [(float(x), float(y), int(rng.integers(2, 6)), float(rng.random()), float(rng.uniform(50, 100))) for y, x in pts]


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def amt(t):
    if t < 1.2: return ease(t / 1.2)
    if t < 7.5: return 1 + 0.6 * (t - 1.2) / 6.3
    return 1.6 * (1 - ease((t - 7.5) / 2.5))


def bgM(k):
    s = 1 + 0.06 * k; a = 1.8 * k
    M = cv2.getRotationMatrix2D(C, a, s); M[0, 2] -= 25 * k; return M


def sparkle_layer(t, M):
    L = np.zeros((H, W), np.float32)
    for x, y, n, ph, sz in SP:
        v = max(0.0, math.sin(2 * math.pi * (n * t / P + ph))) ** 3
        if v < 0.02: continue
        px, py = M @ np.float32([x, y, 1])
        r = int(sz * 1.2); x0, x1 = int(max(px - r, 0)), int(min(px + r, W)); y0, y1 = int(max(py - r, 0)), int(min(py + r, H))
        if x1 <= x0 or y1 <= y0: continue
        dx = xx[y0:y1, x0:x1] - px; dy = yy[y0:y1, x0:x1] - py
        s = sz * (0.6 + 0.4 * v)
        star = np.exp(-(dy / 2.6) ** 2) * np.exp(-np.abs(dx) / (s * 0.3)) + np.exp(-(dx / 2.6) ** 2) * np.exp(-np.abs(dy) / (s * 0.3))
        rot = (dx + dy) / 1.414; rot2 = (dx - dy) / 1.414
        diag = (np.exp(-(rot2 / 1.2) ** 2) * np.exp(-np.abs(rot) / (s * 0.15)) + np.exp(-(rot / 1.2) ** 2) * np.exp(-np.abs(rot2) / (s * 0.15))) * 0.5
        glow = np.exp(-(dx * dx + dy * dy) / (2 * (s * 0.12) ** 2))
        L[y0:y1, x0:x1] = np.maximum(L[y0:y1, x0:x1], v * np.clip(star + diag + glow, 0, 1))
    return L


def frame(t):
    t = t % P; k = amt(t)
    M = bgM(k)
    f = cv2.warpAffine(BG, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    sp = sparkle_layer(t, M)[..., None]
    f = 255 - (255 - f) * (1 - sp * 0.95)
    return f * (1 - MEN[..., None]) + FGI


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.6, 1.5, 6.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'sites', len(SP))
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'pb_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
