"""Trumpcare art: the Sanders and El-Sayed panels start tucked behind the stethoscope panel and slide out to their
places (0.15s-1.0s, easing out with a small settle), casting shadows as they go; they slide back in behind it just
before the loop point. Slow push-in. Behind the side panels: the grey backdrop and the pink-to-orange band
(rebuilt as a gradient between its visible ends, y 334-747). Once settled the frame crossfades to the exact art. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
L, C, R = (127, 128, 640, 952), (704, 56, 1216, 1007), (1281, 128, 1794, 952)
PINK = np.array([247, 111, 151], np.float32); ORNG = np.array([247, 179, 109], np.float32); GREY = np.array([215, 215, 215], np.float32)
xx = np.arange(W, dtype=np.float32)
# the band: pink at x<=123 and x>=1798, orange at 644-700 and 1220-1277; gradient under the side panels
col = np.zeros((W, 3), np.float32)
for x in range(W):
    if x <= 640: u = np.clip((x - 123) / (644 - 123), 0, 1); col[x] = PINK * (1 - u) + ORNG * u
    elif x >= 1277: u = np.clip((x - 1277) / (1798 - 1277), 0, 1); col[x] = ORNG * (1 - u) + PINK * u
    else: col[x] = ORNG
plate = np.empty_like(art); plate[:] = GREY
plate[334:747, 63:1855] = col[None, 63:1855, :]
def box(b, pad=0):
    m = np.zeros((H, W), np.float32); x0, y0, x1, y1 = b; m[y0 - pad:y1 + pad, x0 - pad:x1 + pad] = 1; return m
def shadow(m, k=1.0):
    return np.roll(np.roll(cv2.GaussianBlur(m, (0, 0), 16), 12, 0), 6, 1) * 0.35 * k

def ease_out(u): u = min(1, max(0, u)); return 1 - (1 - u) ** 3
def slide(t):
    """0 = tucked behind the centre panel, 1 = in place"""
    a = ease_out((t - 0.15) / 0.85)
    a += 0.03 * math.sin(math.pi * min(1, max(0, (t - 1.0) / 0.25)))     # small settle past and back
    back = min(1, max(0, (t - 9.05) / 0.6)); back = back * back * (3 - 2 * back)
    return a * (1 - back)

def layers(t, rest=False):
    s = 1.0 if rest else slide(t)
    f = plate.copy()
    for b, home in ((L, -1), (R, 1)):
        x0 = b[0]; off = (C[0] - b[0]) * (1 - s)                          # start where the centre panel is
        M = np.float32([[1, 0, off], [0, 1, 0]])
        m = cv2.warpAffine(box(b), M, (W, H)); c = cv2.warpAffine(art * box(b)[..., None], M, (W, H), flags=cv2.INTER_LINEAR)
        f = f * (1 - shadow(m)[..., None]); f = f * (1 - m[..., None]) + c
    mc = box(C)
    f = f * (1 - shadow(mc)[..., None]); f = f * (1 - mc[..., None]) + art * mc[..., None]
    return f

def frame(t):
    # composited layers while the panels move; crossfade to the exact art once they've settled (and back out)
    w = min(1, max(0, (t - 1.15) / 0.25)) * (1 - min(1, max(0, (t - 8.95) / 0.1)))
    f = art if w >= 1 else (layers(t) * (1 - w) + art * w)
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
