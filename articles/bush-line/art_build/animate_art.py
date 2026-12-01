"""Bush Line art: the chart line starts black; at 0.15s a white-hot pulse starts slow and accelerates down it from the top to the
arrowhead, filling it red behind it, and the arrowhead flashes as it lands. Meanwhile Trump's face (with the line)
drifts slowly left, scaling up about the right edge so that edge stays covered, and the two Bushes (person matte, cutout.py)
shrink away from him toward the bottom-left corner. The grid behind them is rebuilt
(measured spacing). Late in the loop everything eases back and the line fades to black again, so the loop is seamless.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
from collections import deque
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
lum = art.mean(2)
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
FRAC = cv2.dilate(FRAC, np.ones((7, 7), np.uint8))                    # cover the line's anti-aliased edge too
END = cv2.GaussianBlur((FRAC > 0.93).astype(np.float32) * ALPHA, (0, 0), 3)
LCOL = np.clip(cv2.dilate(ALPHA, np.ones((3, 3), np.uint8)), 0, 1)     # where to recolour the line

# --- layers -------------------------------------------------------------------------------------------------------
BUSH = np.array(Image.open('bushes.png')).astype(np.float32) / 255     # cutout.py --keep all --box 0,60,1230,1080
_br = (lum > 18).astype(np.uint8) * (1 - (BUSH > 0.3)).astype(np.uint8) * (1 - LINE)
_br = cv2.morphologyEx(_br, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))           # drops the 1-2px grid lines
_n, _l, _s, _ = cv2.connectedComponentsWithStats(_br, 8)
_face = (_l == 1 + int(np.argmax(_s[1:, 4]))).astype(np.uint8)
_ff = np.pad(1 - _face, 1, constant_values=1).astype(np.uint8); _mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(_ff, _mk, (0, 0), 0); _face = np.maximum(_face, _ff[1:-1, 1:-1])     # fill the dark pores/holes
_face = cv2.morphologyEx(_face, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
# the face is everything above (= right of) the descending chart line: built from the line's geometry, not from
# brightness, so the deep shadows under the nose, lip and chin stay part of him.
_top = np.full(W, -1)
_lx = np.where(LINE.any(0))[0]
for x in _lx: _top[x] = np.where(LINE[:, x])[0].min() + 6               # just inside the line, which covers the seam
_geo = np.zeros((H, W), np.float32)
for x in range(W):
    if x > _lx.max(): _geo[:, x] = 1
    elif _top[x] >= 0: _geo[:_top[x], x] = 1
_geo *= (1 - (BUSH > 0.3))
FACE = np.clip(_geo + cv2.dilate(ALPHA, np.ones((3, 3), np.uint8)), 0, 1)

# the grid: black, faint minor lines every 48.7px, bright major lines every 243.5px (measured)
def gridlines(n, off, sp):
    c = np.arange(n, dtype=np.float32)[:, None]
    k = np.arange(-2, int(n / sp) + 3, dtype=np.float32)[None, :] * sp + off
    return np.clip(1 - np.abs(c - k), 0, 1).max(1)
_mx, _my = gridlines(W, 89.5, 243.5), gridlines(H, 157.5, 243.5)
_nx, _ny = gridlines(W, 89.5, 48.7), gridlines(H, 157.5, 48.7)
_minor = np.maximum(_nx[None, :], _ny[:, None]); _major = np.maximum(_mx[None, :], _my[:, None])
PLATE = np.repeat(np.maximum(1 + 31 * _minor, 219 * _major)[..., None], 3, 2).astype(np.float32)

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def amt(t): return ease((t - 0.15) / 6.0) * (1 - ease((t - 7.6) / 2.2))
BLACK = np.array([16, 16, 16], np.float32)

def colour(t):
    """the art with the line recoloured: black, filling red behind the pulse, back to black at the end"""
    u = (t - 0.15) / 2.4
    p = min(1.0, max(0.0, u)) ** 2.6 if u > 0 else -1.0             # starts slow, speeds up all the way down
    back = ease((t - 8.9) / 0.9)                                     # red fades back to black for the loop
    filled = np.clip((p - FRAC) / 0.02 + 0.5, 0, 1) * (1 - back)
    k = LCOL * (1 - filled)
    f = art * (1 - k[..., None]) + BLACK * k[..., None]
    if 0 <= u < 1.4:
        head = np.exp(-((FRAC - p) / 0.03) ** 2) * LCOL * (1 if u <= 1 else max(0, 1.4 - u) / 0.4)
        arrive = END * max(0, 1 - abs(u - 1.05) / 0.25)
        glow = cv2.GaussianBlur(head + arrive, (0, 0), 10)
        f = 255 - (255 - f) * (1 - np.clip(1.4 * glow, 0, 0.9)[..., None] * np.array([1, 0.55, 0.45], np.float32))
        hot = np.clip(head + arrive, 0, 1)[..., None]
        f = f * (1 - hot) + np.array([255, 235, 215], np.float32) * hot
    return f

def M(s, ax, ay): return np.float32([[s, 0, (1 - s) * ax], [0, s, (1 - s) * ay]])

def frame(t):
    f = colour(t); a = amt(t)
    if a <= 0: return f
    Mf = M(1 + 0.05 * a, W, 540); Mb = M(1 - 0.08 * a, 0, H)
    out = PLATE.copy()
    fa = cv2.warpAffine(FACE, Mf, (W, H))[..., None]
    out = out * (1 - fa) + cv2.warpAffine(f * FACE[..., None], Mf, (W, H), flags=cv2.INTER_CUBIC)
    ba = cv2.warpAffine(BUSH, Mb, (W, H))[..., None]
    out = out * (1 - ba) + cv2.warpAffine(f * BUSH[..., None], Mb, (W, H), flags=cv2.INTER_CUBIC)
    # crossfade to the untouched frame while the motion is tiny, so the start/end match the art exactly
    w = min(1.0, a / 0.03)
    return f * (1 - w) + out * w

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        for t in map(float, sys.argv[1:]): Image.fromarray(np.clip(frame(t), 0, 255).astype(np.uint8)).save(f'_t{t:.2f}.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
