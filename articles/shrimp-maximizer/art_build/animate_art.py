"""Shrimp maximizer art: an endless conveyor of shrimp. The wallpaper repeats exactly along V1 = (1201, 200) px (source
res), so the school slides head-first (left, slightly up) by one V1 per 10s loop. Every source point p reads the
original art at p - k(p)*V1, where k counts strip crossings: strips are bounded by a seam line SEAM chosen where
the art and its V1-shifted copy agree, so the copies join cleanly and output(t+10s) == output(t).
First second: a quick forward surge (lurch), easing back into the steady cruise.
Run from art_build/. Writes ../art_loop.mp4 (+ still_1920.png)"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
src = np.array(Image.open('../source.jpg').convert('RGB')).astype(np.float32)
SH, SW = src.shape[:2]
V1 = np.float64([1201, 200])
S0, S1 = np.float64([900, 0]), np.float64([300, 1488])        # seam line (source coords) through low-error region
D = S1 - S0
B = np.linalg.inv(np.column_stack([V1, D]))                   # p - S0 = c*V1 + e*D  ->  (c, e)
WIN_Y0, WIN_H = 260, 1240; WIN_W = WIN_H * 16 / 9; WIN_X0 = (SW - WIN_W) / 2
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
BX = WIN_X0 + (xx + 0.5) * WIN_W / W - 0.5; BY = WIN_Y0 + (yy + 0.5) * WIN_H / H - 0.5


def s_of(t):
    t = t % P
    return t / P + 0.045 * (1 - math.exp(-t / 0.16)) * (1 - t / P)


def frame(t, report=False):
    s = s_of(t)
    px = BX + s * V1[0]; py = BY + s * V1[1]
    c = B[0, 0] * (px - S0[0]) + B[0, 1] * (py - S0[1])
    k = np.floor(c)
    mx = (px - k * V1[0]).astype(np.float32); my = (py - k * V1[1]).astype(np.float32)
    if report: print('out of source', ((mx < 0) | (mx > SW - 1) | (my < 0) | (my > SH - 1)).mean())
    return cv2.remap(src, mx, my, cv2.INTER_AREA if False else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


if __name__ == '__main__':
    Image.fromarray(np.clip(frame(0), 0, 255).astype(np.uint8)).save('still_1920.png')
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        for t in np.linspace(0, 10, 41): frame(t, report=t in (0, 5)) if False else None
        mx = max(0, 0)
        fr = [np.clip(frame(t, True), 0, 255).astype(np.uint8) for t in (0.0, 0.5, 3.3, 6.6, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'sh_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
