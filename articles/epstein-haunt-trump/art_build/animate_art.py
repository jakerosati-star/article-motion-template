"""Epstein haunt art: the two blue ghost figures on the left drift slowly (each on its own path) and flicker; a cold
light pulses behind them; at the start (and again at 5s) three ghost echoes peel off the figures one after another and slide out, fading.
The whole frame pushes in slowly (~4%) on Trump's face and back out, peaking at 5s. Trump is never warped: the ghost
region is a soft geometric mask left of his shoulder line, and the push-in is a uniform zoom of the whole frame.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bound = np.where(yy < 650, 1100.0, 1100.0 - (yy - 650) / 430 * 280)          # Trump's shoulder line
GH = cv2.GaussianBlur(np.clip((bound - xx) / 60, 0, 1), (0, 0), 25)          # ghost region
SPLIT = np.clip((xx - 470) / 180, 0, 1)                                       # 0 = left ghost, 1 = right ghost
FACE = (1450.0, 600.0)
EDGE = np.clip((xx - 10) / 140, 0, 1)                                       # keep echoes off the left frame edge
GLOW = np.exp(-(((xx - 470) / 330) ** 2 + ((yy - 560) / 420) ** 2))[..., None] * np.float32([150, 175, 255]) / 255


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def flicker(t):
    w = 2 * math.pi * t / P
    v = 0.05 * math.sin(7 * w + 0.4) + 0.035 * math.sin(13 * w + 1.9) + 0.025 * math.sin(23 * w + 0.7)
    for t0 in (0.35, 0.55, 3.8, 6.9, 7.05):                                   # quick dips
        v -= 0.16 * math.exp(-((t - t0) / 0.045) ** 2)
    return 1 + v


def shift_field(t):
    w = 2 * math.pi * t / P
    a = (9 * math.sin(w), 7 * math.sin(2 * w + 0.6))                          # left ghost (dx, dy)
    b = (-8 * math.sin(w + 1.2), 9 * math.sin(2 * w + 2.2))                   # right ghost
    dx = a[0] * (1 - SPLIT) + b[0] * SPLIT; dy = a[1] * (1 - SPLIT) + b[1] * SPLIT
    return dx, dy


def frame(t):
    t = t % P
    dx, dy = shift_field(t)
    ghost = cv2.remap(art, xx - dx, yy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    pulse = 0.5 - 0.5 * math.cos(2 * math.pi * 2 * t / P)                    # two cold pulses per loop
    ghost = ghost * flicker(t) * (1 + 0.10 * pulse)
    ghost = 255 - (255 - ghost) * (1 - GLOW * 0.22 * pulse)
    # echoes: three copies of the ghosts peel off one after another, slide out and fade (0-2.8s, again at 5s)
    base = ghost.copy()
    for t0 in (0.0, 5.0):
        for j, (st, dxm, dym, op) in enumerate(((0.0, 200, -20, 0.8), (0.35, -150, 15, 0.65), (0.7, 320, -35, 0.55))):
            u = (t - t0 - st) / 2.1
            if not 0 <= u < 1: continue
            e = min(u / 0.08, 1.0) * (1 - ease((u - 0.08) / 0.92)) * op
            s = 1 + 0.08 * ease(u)
            M = np.float32([[s, 0, dxm * ease(u) + 470 * (1 - s)], [0, s, dym * ease(u) + 540 * (1 - s)]])
            ec = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            em = cv2.warpAffine(GH, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * GH * EDGE
            ec = ec * np.float32([0.8, 0.9, 1.15])
            al = (e * em)[..., None]
            ghost = 255 - (255 - ghost) * (1 - al * np.clip(ec, 0, 255) / 255)
    f = art * (1 - GH[..., None]) + ghost * GH[..., None]
    s = 1 + 0.04 * (0.5 - 0.5 * math.cos(2 * math.pi * t / P))
    M = np.float32([[s, 0, FACE[0] * (1 - s)], [0, s, FACE[1] * (1 - s)]])
    return cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.6, 1.1, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ep_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
