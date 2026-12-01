"""Van Hollen/Schumer art: a spotlight swings onto Van Hollen. The loop opens with the yellow circle switched off
(bare paper behind him and the lectern); at 0.15s it swings in from the upper left as a soft-edged pool of light,
growing and sharpening as it travels, lands on its spot with a slight overshoot and a bright flash and glow, and
settles into the exact art. A soft glow pulses off it again mid-loop, and near the end it switches off (dims and
shrinks) so the loop is seamless. Van Hollen (vh.png, cutout.py) and the lectern (colour mask: the wood is
grey, the circle yellow, the paper cream) stay in front of it. Slow push-in.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VH = np.array(Image.open('vh.png')).astype(np.float32) / 255
POD = cv2.GaussianBlur(np.load('podium.npy').astype(np.float32), (0, 0), 0.7)
FG = np.maximum(VH, POD)
# both are black-and-white photos: lay them back in grey, so the yellow fringe in their soft edges doesn't show
# against bare paper while the light is off
FGA = np.repeat(art.mean(2, keepdims=True), 3, 2)
CX, CY, R = 960.5, 720.1, 696.0                           # the circle, least-squares fit to its paper edge
r0 = np.sqrt((xx - CX) ** 2 + (yy - CY) ** 2)
YEL = np.median(art[(r0 < 600) & (FG < 0.02) & (art[..., 2] < 140)].reshape(-1, 3), 0)
PAP = np.median(art[(r0 > 670) & (FG < 0.02) & (art.mean(2) > 200)].reshape(-1, 3), 0)
# paper where the circle was: the paper colour with a fine grain like the visible paper
grain = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 4, (H, W)).astype(np.float32), (0, 0), 0.8)
inner = (r0 < R + 9)[..., None]
PLATE = np.where(inner, PAP[None, None, :] + grain[..., None], art)

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def eout(u): u = min(1, max(0, u)); return 1 - (1 - u) ** 3

def spot(t):
    """(centre x, centre y, radius, edge softness, opacity, flash) of the light, or None when it is at rest"""
    if t < 0.15: return (CX, CY, R, 30, 0.0, 0.0)
    if t < 1.15:                                              # swing in along an arc from the upper left
        u = (t - 0.15) / 1.0; e = eout(u)
        ang = (1 - e) * 1.25                                  # radians off its final bearing
        dx, dy = -900 * math.sin(ang), -520 * (1 - math.cos(ang)) - 120 * (1 - e)
        over = 1 + 0.025 * math.sin(math.pi * min(1, u * 1.15))           # a slight overshoot in size
        return (CX + dx, CY + dy, R * (0.6 + 0.4 * e) * over, 30 * (1 - e) + 1.2, min(1, u / 0.25), 0.0)
    if t < 1.55: return (CX, CY, R, 1.2, 1.0, max(0, 1 - (t - 1.15) / 0.4))
    if t < 9.25: return None
    if t < 9.85:                                              # switch off: dims and shrinks, edge softens
        u = ease((t - 9.25) / 0.6)
        return (CX, CY, R * (1 - 0.12 * u), 1.2 + 25 * u, 1 - u, 0.0)
    return (CX, CY, R, 30, 0.0, 0.0)

def composite(cx, cy, rad, soft, op, fl):
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    a = np.clip((rad - d) / soft + 0.5, 0, 1) * op
    col = YEL + (255 - YEL) * 0.55 * fl                       # the flash whitens it
    f = PLATE * (1 - a[..., None]) + col * a[..., None]
    halo = np.exp(-np.maximum(d - rad, 0) / 90) * (d > rad - 2) * (0.25 * op + 0.5 * fl)
    f = 255 - (255 - f) * (1 - halo[..., None] * np.array([1.0, 0.95, 0.55], np.float32) * 0.6)
    return f * (1 - FG[..., None]) + FGA * FG[..., None]

def frame(t):
    s = spot(t)
    if s is None: f = art.copy()
    else:
        f = composite(*s)
        if 1.15 <= t < 1.55:                                  # settle into the exact art behind the flash
            w = ease((t - 1.25) / 0.3); f = f * (1 - w) + art * w
            fl = s[5]; d = r0
            f = 255 - (255 - f) * (1 - (((d < R) * 0.5 * fl) * (1 - FG))[..., None] * np.array([1, 1, 0.8], np.float32))
            halo = np.exp(-np.maximum(d - R, 0) / 90) * (d > R - 2) * 0.5 * fl * (1 - FG)
            f = 255 - (255 - f) * (1 - halo[..., None] * np.array([1.0, 0.95, 0.55], np.float32) * 0.6)
        elif 9.25 <= t < 9.4:                                 # and back out of it
            w = ease((t - 9.25) / 0.15); f = art * (1 - w) + f * w
    # a soft glow breathing off the circle mid-loop
    g = max(0.0, math.sin(math.pi * (t - 4.6) / 1.6)) if 4.6 <= t < 6.2 else 0.0
    if g > 0:
        halo = np.exp(-np.maximum(r0 - R, 0) / 110) * (r0 > R - 2) * 0.45 * g * (1 - FG)
        f = 255 - (255 - f) * (1 - halo[..., None] * np.array([1.0, 0.95, 0.55], np.float32) * 0.6)
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.04 * e
    Mz = np.float32([[z, 0, (1 - z) * 1250], [0, z, (1 - z) * 480]])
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
