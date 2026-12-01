"""El-Sayed art: a slow push-in on El-Sayed's face, and a soft shine sweeping across him (his head and upper body,
person matte) at 0.2s and again, gentler, at 5.5s. Nothing is distorted or cut out; the shine is a light pass on top.
The push-in returns by the loop point, so frame 0 = the art.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
AB = cv2.GaussianBlur(np.load('abdul_mask.npy').astype(np.float32), (0, 0), 2)   # head, neck, upper sweater
CX, CY = 985.0, 330.0                                                             # his face

def shine(t):
    v = np.zeros((H, W), np.float32)
    for t0, dur, k in ((0.2, 1.1, 1.0), (5.5, 1.3, 0.7)):
        u = (t - t0) / dur
        if 0 <= u < 1:
            pos = 700 + 650 * u                                        # band travels left to right across him
            band = np.exp(-(((xx - pos) + 0.45 * (yy - 350)) / 85) ** 2)
            v += band * k * math.sin(math.pi * u) ** 0.7
    return v * AB

def frame(t):
    s = shine(t)
    f = 255 - (255 - art) * (1 - (0.75 * s)[..., None] * np.array([1.0, 0.97, 0.9], np.float32))   # warm white, screen
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.08 * e
    Mz = np.float32([[z, 0, (1 - z) * CX], [0, z, (1 - z) * CY]])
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
