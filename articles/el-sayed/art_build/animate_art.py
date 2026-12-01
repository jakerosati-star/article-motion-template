"""El-Sayed art: El-Sayed steps forward out of the collage. He (head, neck and upper sweater, from the person matte,
feathered out across his chest) scales up while everyone and everything else scales down and dims a touch, starting
at 0.1s and easing in over ~3s; he holds, then both ease back to the original framing by the loop point, so frame 0
= the art. Both scale about his chest (990, 600), where his layer fades out, so the seam stays aligned and the
shrunk copy of him in the background is always covered by the grown one.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
FG = np.load('abdul_mask.npy').astype(np.float32)          # built from abdul.png + the isnet matte, fades out y 550-620
FGC = art * FG[..., None]
ANCHOR = (990.0, 600.0)
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = np.clip((np.sqrt(((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H * 0.7)) ** 2) - 0.5) / 0.6, 0, 1)

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def amt(t): return ease((t - 0.1) / 3.2) * (1 - ease((t - 7.3) / 2.5))

def M(s): return np.float32([[s, 0, (1 - s) * ANCHOR[0]], [0, s, (1 - s) * ANCHOR[1]]])

def frame(t):
    a = amt(t)
    if a <= 0: return art.copy()
    sb = 1 - 0.035 * a; sf = 1 + 0.08 * a
    b = cv2.warpAffine(art, M(sb), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    b = b * ((1 - 0.12 * a) * (1 - 0.35 * a * VIG))[..., None]
    fa = cv2.warpAffine(FG, M(sf), (W, H))[..., None]
    fc = cv2.warpAffine(FGC, M(sf), (W, H), flags=cv2.INTER_CUBIC)
    sh = cv2.GaussianBlur(fa[..., 0], (0, 0), 25)[..., None] * 0.4 * a
    b = b * (1 - sh * (1 - fa))
    return b * (1 - fa) + fc

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        for t in map(float, sys.argv[1:]): Image.fromarray(np.clip(frame(t), 0, 255).astype(np.uint8)).save(f'_t{t:.2f}.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
