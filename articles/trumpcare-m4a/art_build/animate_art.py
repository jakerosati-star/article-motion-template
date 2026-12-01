"""Trumpcare art: the three photo panels (Sanders, the stethoscope, El-Sayed) pop up toward the camera one after
another and drop back into place with a bounce, their shadows deepening while lifted (0.15s, 0.32s, 0.49s, again at
5s); slow push-in. Panels only ever scale UP from their own place, so nothing behind them is exposed.
Frame 0 = the art. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
PANELS = [(127, 128, 640, 952), (704, 56, 1216, 1007), (1281, 128, 1794, 952)]
MASKS = []
for x0, y0, x1, y1 in PANELS:
    m = np.zeros((H, W), np.float32); m[y0:y1, x0:x1] = 1; MASKS.append(m)
STARTS = [0.15, 0.32, 0.49]
def lift(k, t):
    """scale factor: up to 1.07, then lands with a small bounce"""
    for b in (0.0, 4.85):
        u = (t - b - STARTS[k]) / 0.7
        if 0 <= u < 1:
            if u < 0.3: return 1 + 0.07 * math.sin(math.pi / 2 * u / 0.3)
            v = (u - 0.3) / 0.7; return 1 + 0.07 * (1 - v) ** 2 * abs(math.cos(2.5 * math.pi * v))
    return 1.0

def frame(t):
    f = art.copy()
    order = sorted(range(3), key=lambda k: lift(k, t))            # lifted panels drawn on top
    for k in order:
        s = lift(k, t)
        if s == 1.0: continue
        x0, y0, x1, y1 = PANELS[k]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        M = np.float32([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]])
        a = cv2.warpAffine(MASKS[k], M, (W, H))[..., None]; c = cv2.warpAffine(art * MASKS[k][..., None], M, (W, H), flags=cv2.INTER_CUBIC)
        h = (s - 1) / 0.07
        sh = cv2.GaussianBlur(a[..., 0], (0, 0), 14 + 16 * h)[..., None] * 0.45 * h
        f = f * (1 - np.roll(np.roll(sh, int(10 + 14 * h), 0), int(6 + 8 * h), 1))
        f = f * (1 - a) + c
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.04 * e
    Mz = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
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
