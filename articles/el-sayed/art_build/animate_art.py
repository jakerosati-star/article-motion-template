"""El-Sayed art: a slow camera drift across the collage that pushes in on El-Sayed, and light sweeps glinting
across the blue collage panels (0.2s, again at 5s), keyed to the blue so no one's face is touched. (A waving sign
was tried and dropped: the sign overlaps the man in glasses, so moving it bent his face.) Frame 0 = the art.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
def poly(pts):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.int32(pts)], 1); return m.astype(np.float32)
SIGN = cv2.GaussianBlur(poly([(1240, 40), (1770, 150), (1700, 470), (1170, 360)]) + poly([(1150, 230), (1260, 230), (1240, 560), (1150, 560)]) * 0.8, (0, 0), 14)
SIGN = np.clip(SIGN, 0, 1) * np.clip((560 - yy) / 120, 0, 1)        # the arm fades out lower down
BLUE = np.clip((b - r - 40) / 50, 0, 1)
CX, CY = 990, 380                                                     # El-Sayed's face

def pump(t):
    v = 0.0
    for t0, n in ((0.15, 3), (4.8, 3)):
        u = (t - t0) / 0.45
        if 0 <= u < n: v = math.sin(math.pi * (u % 1)) * (1 - u / n * 0.3)
    return v

def frame(t):
    f = art.copy()
    for t0 in (0.2, 5.0):
        u = (t - t0) / 0.9
        if 0 <= u < 1:
            pos = -400 + (W + 800) * u
            sweep = np.exp(-(((xx - pos) + 0.6 * yy) / 120) ** 2) * math.sin(math.pi * u)
            f = 255 - (255 - f) * (1 - (0.55 * sweep * BLUE)[..., None])
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.07 * e
    drift = 40 * math.sin(TAU * t / P)                                 # sideways drift, back by the loop point
    Mz = np.float32([[z, 0, (1 - z) * CX + drift], [0, z, (1 - z) * CY]])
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
