"""Mashed Potatoes and Megatons art: the blast flares (a white-hot flash through the cloud and sky at 0.15s that
settles into a pulsing glow, again at 5.2s), the mushroom cloud churns (a slow rolling, upward-billowing
displacement confined to the cloud, kept clear of the hands, wishbone and arms), and the diners catch the flash as
warm light. Slow push-in. Frame 0 = the art; every motion is back at rest by the loop point.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lum = art.mean(2)
def poly(pts):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.int32(pts)], 1); return m.astype(np.float32)
CLOUD = poly([(380, 300), (430, 120), (600, 40), (800, 30), (980, 120), (1060, 330), (1040, 480), (990, 560),
              (1000, 760), (1080, 840), (330, 840), (420, 700), (470, 520), (390, 440)])
KEEP = poly([(570, 410), (850, 410), (850, 700), (570, 700)]) + poly([(400, 800), (430, 700), (600, 560), (680, 600), (560, 760), (460, 820)])
WARP = cv2.GaussianBlur(CLOUD * (1 - np.clip(KEEP, 0, 1)), (0, 0), 25)
BRIGHT = np.clip((lum - 120) / 100, 0, 1) * cv2.GaussianBlur(CLOUD, (0, 0), 40)   # where the blast light is
SKY = cv2.GaussianBlur((art[..., 0] - np.maximum(art[..., 1], art[..., 2]) > 60).astype(np.float32), (0, 0), 6)
FACES = cv2.GaussianBlur(poly([(60, 280), (300, 280), (300, 600), (60, 600)]) + poly([(1190, 190), (1470, 190), (1470, 520), (1190, 520)]), (0, 0), 30)

rng = np.random.default_rng(4)
def noise(s):
    z = rng.random((H // s + 3, W // s + 3)).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(z, (W + 3 * s, H + 3 * s), interpolation=cv2.INTER_CUBIC)[s:s + H, s:s + W], (0, 0), s / 3)
NX, NY = noise(90) - 0.5, noise(90) - 0.5
def flash(t):
    v = 0.0
    for t0 in (0.15, 5.2):
        u = t - t0
        if 0 <= u < 1.6: v = max(v, (min(1, u / 0.06)) * math.exp(-u * 2.6))
    return v
def churn(t):
    return math.sin(math.pi * t / P) ** 2                      # 0 at the loop point

def frame(t):
    c = churn(t); ph = TAU * t / P
    # rolling: the noise field scrolls upward through the cloud over the loop
    sy = int(round((t / P) * H)) % H
    nx = np.roll(NX, -sy, 0); ny = np.roll(NY, -sy, 0)
    dx = (16 * nx + 5 * np.sin(yy / 70 - 2 * ph)) * WARP * c
    dy = (16 * ny - 6 * (0.5 + 0.5 * np.sin(xx / 90 + ph))) * WARP * c
    f = cv2.remap(art, xx - dx, yy - dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    fl = flash(t); pulse = 0.08 * c * (0.5 + 0.5 * math.sin(TAU * t / 1.7))
    g = np.clip((fl * 0.75 + pulse) * BRIGHT + fl * 0.25 * SKY, 0, 1)[..., None]
    f = 255 - (255 - f) * (1 - g * np.array([1.0, 0.92, 0.75], np.float32))     # white-hot light, screen blend
    warm = (fl * 0.22 * FACES)[..., None]
    f = 255 - (255 - f) * (1 - warm * np.array([1.0, 0.7, 0.4], np.float32))     # flash on the diners' faces
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * W * 0.45], [0, z, (1 - z) * H * 0.45]])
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
