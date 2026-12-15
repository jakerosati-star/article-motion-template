"""Arrest ICE art: two-panel meme escalation. Left panel ("ABOLISH ICE") stays calm, a slow drift in and out.
Right panel ("ARREST ICE") punch-zooms at 0.15s (big) and every 2.5s after (smaller): a hard 2-frame jolt in toward
the eyes, rigid camera shake on twos, then it eases back; on each hit the glowing eyes flare (bloom + star rays).
The panel moves as one rigid image (no warping); punches decay out before 10s and the drift is a cosine, so the loop
is seamless. Run from art_build/. Writes ../art_loop.mp4 (arg 9x16: ../art_loop_9x16.mp4, art at 88% bottom-left on black)"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
XS = 736                                    # panel split
EYES = np.float32([[1055, 394], [1418, 386]]); C = np.float32([1328, 260])   # zoom centre between the eyes and the ARREST ICE text, so the text stays in panel
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
HITS = [(0.15, 1.0), (2.65, 0.45), (5.15, 0.55), (7.65, 0.45)]


def hit_env(t):
    v = []
    for t0, g in HITS:
        tau = t - t0
        if tau < 0: v.append(0.0); continue
        rise = min(tau / (2 / FPS), 1.0)
        v.append(g * rise * math.exp(-max(tau - 2 / FPS, 0) / 0.4))
    return v


def rng(i): return np.random.default_rng(i * 131 + 7)


def frame_i(i):
    t = (i % N) / FPS; e = 0.5 - 0.5 * math.cos(2 * math.pi * t / P)
    hv = hit_env(t); h = sum(hv)
    # ---- right panel: punch zoom + shake
    z = 1 + 0.012 * e + 0.075 * h
    sh = rng((i % N) // 2).uniform(-1, 1, 2).astype(np.float32) * 10 * min(h, 1.0) ** 1.2
    sx = C[0] + (xx - C[0] - sh[0]) / z; sy = C[1] + (yy - C[1] - sh[1]) / z
    sx = np.clip(sx, XS + 1, W - 1)
    right = cv2.remap(art, sx, np.clip(sy, 0, H - 1), cv2.INTER_LINEAR)
    # eye flare at the transformed eye positions
    glow = np.zeros((H, W), np.float32)
    k = min(h, 1.2)
    if k > 0.01:
        for ex, ey in EYES:
            px = C[0] + (ex - C[0]) * z + sh[0]; py = C[1] + (ey - C[1]) * z + sh[1]
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            glow += k * (0.9 * np.exp(-d2 / (2 * 38.0 ** 2)) + 0.45 * np.exp(-d2 / (2 * 110.0 ** 2)))
            for ang in (0, 60, 120):
                a = math.radians(ang + 15); dx, dy = xx - px, yy - py
                along = dx * math.cos(a) + dy * math.sin(a); across = -dx * math.sin(a) + dy * math.cos(a)
                glow += k * 0.55 * np.exp(-(across / 3.5) ** 2) * np.exp(-np.abs(along) / (160 * k + 40))
    glow = np.clip(glow, 0, 1)[..., None]
    right = 255 - (255 - right) * (1 - glow * np.float32([1.0, 0.93, 0.9]))
    # ---- left panel: calm slow drift
    zl = 1 + 0.025 * e; cl = (368.0, 560.0)
    lx = np.clip(cl[0] + (xx - cl[0]) / zl, 0, XS - 1); ly = cl[1] + (yy - cl[1]) / zl
    left = cv2.remap(art, lx, ly, cv2.INTER_LINEAR)
    m = (xx >= XS)[..., None]
    return np.where(m, right, left)


def frame(t): return frame_i(int(round(t * FPS)))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.2, 0.6, 2.7, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ai_test.png')
        sys.exit()
    S9 = len(sys.argv) > 1 and sys.argv[1] == '9x16'   # 9x16: art scaled to 88%, bottom-left, so ARREST ICE clears the right-side buttons
    out = '../art_loop_9x16.mp4' if S9 else '../art_loop.mp4'
    def fit(f):
        if not S9: return f
        k = 0.88; w, h = round(W * k), round(H * k)
        c = np.zeros_like(f); c[H - h:, :w] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA); return c
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(fit(frame_i(i)), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
