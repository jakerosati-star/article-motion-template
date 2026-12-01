"""Bush Line art: a white-hot pulse races down the crashing red chart line from top to the arrowhead (0.1s, again at
4.8s), the line flaring brighter behind it and the arrowhead flashing as it arrives; slow push-in on the two Bushes.
The line itself never moves or comes off, so nothing behind it is exposed. Frame 0 = the art.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
from collections import deque
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
red = np.clip((r - np.maximum(g, b) - 80) / 60, 0, 1)
m = (red > 0.4).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
LINE = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
ALPHA = cv2.GaussianBlur(red * cv2.dilate(LINE, np.ones((5, 5), np.uint8)), (0, 0), 0.6)
# distance along the line from its top end (half-res BFS)
S = 2; lh = cv2.resize(LINE, (W // S, H // S), interpolation=cv2.INTER_NEAREST)
ys, xs = np.where(lh > 0); j = int(np.argmin(ys)); start = (ys[j], xs[j])
d = np.full(lh.shape, -1, np.int32); d[start] = 0; q = deque([start])
while q:
    y, x = q.popleft()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        y2, x2 = y + dy, x + dx
        if 0 <= y2 < lh.shape[0] and 0 <= x2 < lh.shape[1] and lh[y2, x2] and d[y2, x2] < 0:
            d[y2, x2] = d[y, x] + 1; q.append((y2, x2))
FRAC = cv2.resize((np.maximum(d, 0) / d.max()).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
END = cv2.GaussianBlur((FRAC > 0.93).astype(np.float32) * ALPHA, (0, 0), 3)

def pulse(t):
    for t0 in (0.1, 4.8):
        u = (t - t0) / 1.1
        if 0 <= u < 1.4: return u
    return None

def frame(t):
    f = art.copy()
    u = pulse(t)
    if u is not None:
        p = min(1.0, u) ** 1.4                                             # accelerates down the crash
        head = np.exp(-((FRAC - p) / 0.035) ** 2) * ALPHA * (1 if u <= 1 else max(0, 1.4 - u) / 0.4)
        trail = np.clip((p - FRAC) / 0.25, 0, 1) * np.clip(1 - (p - FRAC) / 0.6, 0, 1) * ALPHA * 0.5 * max(0, 1.4 - u) / 1.4
        arrive = END * max(0, 1 - abs(u - 1.05) / 0.25)
        glow = cv2.GaussianBlur(head + arrive, (0, 0), 10)
        f = 255 - (255 - f) * (1 - np.clip(1.4 * glow, 0, 0.9)[..., None] * np.array([1, 0.55, 0.45], np.float32))
        hot = np.clip(head + arrive, 0, 1)[..., None]
        f = f * (1 - hot) + np.array([255, 235, 215], np.float32) * hot
        f = 255 - (255 - f) * (1 - trail[..., None] * np.array([0.6, 0.15, 0.1], np.float32))
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 420], [0, z, (1 - z) * 520]])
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
