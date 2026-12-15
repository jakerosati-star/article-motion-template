"""Nvidia/Enron art as a bad TV signal: a hard glitch hit in the first second (horizontal bands tear and slide,
RGB channels split, snap back) with smaller hits at 4.0s and 7.5s; the grey static crawls, the green streaks
shimmer, a faint scanline rolls down, and the ENRON logo flickers twice like a weak signal. Noise is seeded by
frame index, so frame 300 == frame 0 and the loop is seamless.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
mx, mn = art.max(2), art.min(2); sat = (mx - mn) / (mx + 1)
soft = lambda m, s=1.2: cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
GRAY = soft(sat < 0.25, 1.5)                                  # the black/grey static
LIME = soft((g > 150) & (r > 90) & (b < 110) & (g > r), 1.5)   # nvidia green
LOGO = soft(((r > 150) & (g < 110)) | ((b > 150) & (r < 120)) | ((g > b) & (b > 60) & (r < 90) & (sat > 0.35)), 1.0)

HITS = [(0.12, 0.55, 1.0), (4.0, 0.30, 0.55), (7.5, 0.25, 0.45)]   # start, length, strength
FLICK = [(2.2, 0.20), (8.6, 0.27)]


def rng(i, k): return np.random.default_rng(i % N * 97 + k)


def frame_i(i):
    t = (i % N) / FPS; q = (i % N) // 2                        # on twos for the noisy stuff
    f = art.copy()
    # static crawl: horizontally streaked grain re-rolled every 2 frames
    n = rng(q, 1).standard_normal((H // 3, W // 6)).astype(np.float32)
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_NEAREST)
    f += (GRAY * n * 30)[..., None]
    # green shimmer: per-row brightness ripple
    rows = cv2.GaussianBlur(rng(q, 2).standard_normal((H, 1)).astype(np.float32), (0, 0), 3)[:, 0] * 2.2
    f *= (1 + LIME * 0.045 * rows[:, None])[..., None]
    # rolling scanline (two passes per loop)
    y0 = ((t / 5.0) % 1) * (H + 200) - 100
    band = np.exp(-((np.arange(H) - y0) / 40.0) ** 2).astype(np.float32)
    f += (band * 22)[:, None, None]
    # ENRON logo signal dips
    for t0, d in FLICK:
        if t0 <= t < t0 + d:
            k = 0.5 if int((t - t0) * 15) % 2 == 0 else 0.8
            f = f * (1 - LOGO * (1 - k))[..., None] + (LOGO * (1 - k) * 60)[..., None]
    # glitch hits
    for t0, d, s in HITS:
        if t0 <= t < t0 + d:
            ph = (t - t0) / d; e = s * (1 - ph) ** 0.6
            R = rng(q, 3)
            sh = int(round(e * 18 * (1 if q % 2 else -1)))
            f[..., 0] = np.roll(f[..., 0], sh, 1); f[..., 2] = np.roll(f[..., 2], -sh, 1)
            for _ in range(int(3 + 7 * e)):
                y = int(R.integers(0, H - 20)); h = int(R.integers(12, 110)); dx = int(R.integers(-70, 70) * e)
                f[y:y + h] = np.roll(f[y:y + h], dx, 1)
                if R.random() < 0.3: f[y:y + h] = f[y:y + h] * 0.75 + 255 * 0.25 * LIME[y:y + h, :, None]
    return f


def frame(t): return frame_i(int(round(t * FPS)))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.2, 0.45, 2.3, 4.05, 0.0, 10.0)]
        print('seam', np.abs(fr[4].astype(float) - fr[5]).max())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'nv_test.png')
        Image.fromarray((np.stack([GRAY, LIME, LOGO], 2) * 255).astype(np.uint8)).resize((960, 540)).save(S + 'nv_masks.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame_i(i), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
