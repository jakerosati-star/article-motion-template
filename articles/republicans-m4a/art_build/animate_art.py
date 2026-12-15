"""Republicans / Medicare for All art: a rally on the beat. The signs held up against the sky (two LOVE IT!, two HERO)
double-pump together like a chant ("Medicare! For all!") at 0.1s, 2.6s, 5.1s and 7.6s: a vertical lift that is full
on the upper sign and fades to zero before any head, so faces never move. Depth: the green Trump statue (its own layer)
rises a little while the rally behind it pushes in; a soft sheen slides across the statue in the first 1.6s.
All on a cosine/beat cycle, so the loop is seamless.
Masks: statue = green-hue blob, filled down to the frame bottom. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
TM = cv2.GaussianBlur((np.array(Image.open('trump_mask.png')) > 0).astype(np.float32), (0, 0), 1.5)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def ramp(v, a, b):   # 0 at a -> 1 at b (smoothstep), works for a > b too
    x = np.clip((v - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


# sign zones: (x zero-left, x full-left, x full-right, x zero-right, y full-bottom, y zero-bottom, phase, gain)
ZONES = [(-1, 0, 230, 262, 215, 248, 0.06, 1.0),      # LOVE IT! (left)
         (280, 305, 570, 600, 245, 282, 0.00, 1.0),   # LOVE IT! (centre, raised)
         (984, 1004, 1195, 1222, 150, 190, 0.10, 0.7),  # HERO (left; heads on both sides)
         (1595, 1630, 1920, 1921, 228, 258, 0.04, 1.0)]  # HERO (right, raised)
WZ = [ramp(xx, z[0], z[1]) * ramp(xx, z[3], z[2]) * ramp(yy, z[5], z[4]) * z[7] for z in ZONES]
BEATS = (0.1, 2.6, 5.1, 7.6); A = 13.0


def pump(t):
    v = 0.0
    for b in BEATS:
        for k, g in ((0.0, 1.0), (0.42, 0.75)):                 # double pump
            tau = t - b - k
            if 0 <= tau < 0.38: v += g * math.sin(math.pi * tau / 0.38) ** 1.5
    return v


def frame(t):
    t = t % P; e = 0.5 - 0.5 * math.cos(2 * math.pi * t / P)
    dy = np.zeros((H, W), np.float32)
    for w, z in zip(WZ, ZONES): dy += w * (A * pump(t - z[6]))
    # rally: sign lift, then slow push-in about the crowd
    zc = 1 + 0.04 * e; cx, cy = 960.0, 330.0
    sx = cx + (xx - cx) / zc; sy = cy + (yy - cy) / zc
    crowd = cv2.remap(art, sx, sy + cv2.remap(dy, sx, sy, cv2.INTER_LINEAR), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # statue rises a touch
    ty = -14.0 * e
    st = cv2.remap(art, xx, yy - ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sa = cv2.remap(TM, xx, yy - ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if t < 1.6:   # metallic sheen
        ph = t / 1.6; pos = -300 + 2500 * ph
        band = np.exp(-(((xx - pos) - 0.6 * (yy - 700)) / 110.0) ** 2) * math.sin(math.pi * ph) * 0.28
        st = 255 - (255 - st) * (1 - band[..., None])
    return crowd * (1 - sa[..., None]) + st * sa[..., None]


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.29, 0.71, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'rm_test.png')
        w = sum(WZ); v = art * 0.5; v[..., 1] += 120 * np.clip(w, 0, 1)
        Image.fromarray(v.clip(0, 255).astype(np.uint8)).resize((960, 540)).save(S + 'rm_zones.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
