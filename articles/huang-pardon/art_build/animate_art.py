"""Trump Will Pardon Jensen Huang art: the circuit board comes alive. From the first frame, bright pulses of light race
along the board's traces (bands of light that only light up the fine trace and pad detail of the board, two
directions along the board's axes) behind Trump and Huang, who are never touched by it (person matte + their grey
pixels). Trump's thumbs-up gives a quick double pump at 0.15s (and again at 5.2s), a smooth local warp in place.
Slow push-in. Seamless 10s loop. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lum = art.mean(2); sat = art.max(2) - art.min(2)

# the people: the person matte, plus their black-and-white pixels near it (the matte misses Trump's shirt and tie)
PEOPLE = np.load('people.npy').astype(np.float32)
near = cv2.dilate((PEOPLE > 0.3).astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool)
FG = np.maximum(PEOPLE, ((sat < 20) & near).astype(np.float32))
FG = cv2.morphologyEx(FG, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
FG = np.clip(cv2.GaussianBlur(cv2.dilate(FG, np.ones((5, 5), np.uint8)), (0, 0), 2.5) * 1.2, 0, 1)
BOARD = 1 - FG

# the trace pattern: fine light detail on the board (high-pass luminance) plus the copper/gold pads and edges
hp = lum - cv2.GaussianBlur(lum, (0, 0), 5)
TRACE = np.clip((hp - 2) / 10, 0, 1) + np.clip(((art[..., 0] > 150) & (art[..., 1] > 120) & (sat > 30)).astype(np.float32), 0, 1) * 0.6
TRACE = np.clip(TRACE, 0, 1) * BOARD

# pulse bands travel along the board's two axes (the board is rotated ~ -28 degrees)
ANG = math.radians(-28)
U = xx * math.cos(ANG) + yy * math.sin(ANG); V = -xx * math.sin(ANG) + yy * math.cos(ANG)
rng = np.random.default_rng(4)
LANES = []                       # (axis, lane centre, lane half width, passes per loop, phase, tail length)
for k in range(28):
    ax = k % 2
    lo, hi_ = (-500, 1700) if ax == 1 else (0, 1850)          # lane centres across the board (V for U-lanes, U for V-lanes)
    LANES.append((ax, rng.uniform(lo, hi_), rng.uniform(40, 95), int(rng.integers(1, 3)), rng.uniform(0, 1), rng.uniform(250, 500)))

def pulses(t):
    g = np.zeros((H, W), np.float32)
    for ax, c, hw, sp, ph, tl in LANES:
        along, across = (U, V) if ax == 0 else (V, U)
        lo, hi_ = (-700.0, 2400.0)
        head = lo + ((t / P * sp + ph) % 1) * (hi_ - lo)         # whole passes per loop, so it loops exactly
        d = head - along                                          # > 0 behind the head
        trail = np.where(d >= 0, np.exp(-d / tl), 0.0)
        hot = np.exp(-(d / 30) ** 2)
        lane = np.exp(-((across - c) / hw) ** 2)
        g += (0.8 * trail + 1.2 * hot) * lane
    return g

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
THX, THY, THR = 760.0, 690.0, 190.0               # the fist and thumb
THW = np.exp(-(((xx - THX) ** 2 + (yy - THY) ** 2) / (2 * THR ** 2))).astype(np.float32)
def pump(t):
    v = 0.0
    for t0 in (0.15, 5.2):
        for k in range(2):
            u = (t - t0 - 0.32 * k) / 0.3
            if 0 <= u < 1: v += math.sin(math.pi * u)
    return v

def frame(t):
    p = pump(t)
    f = art
    if p > 0:                                     # the fist pops toward us: a little up and a little larger
        s = 0.045 * p; dy = -14 * p
        mx = xx - ((xx - THX) * s) * THW; my = yy - ((yy - THY) * s + dy) * THW
        f = cv2.remap(art, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    g = np.clip(pulses(t), 0, 1.5) * TRACE
    bloom = cv2.GaussianBlur(g, (0, 0), 6) * BOARD
    col = np.array([0.45, 1.0, 0.7], np.float32)              # electric green-white
    f = 255 - (255 - f) * (1 - np.clip(2.0 * g + 1.4 * bloom, 0, 1)[..., None] * col)
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 1000], [0, z, (1 - z) * 420]])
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
