"""Democratic Party's civil war art: the donkey catches the trophy. The trophy falls in from above the top right,
spinning, and the donkey catches it in its mouth at ~0.75s (a small settle bounce); its ears twitch on the catch and
again twice later. Near the end the donkey tosses the trophy back up and out of frame (9.3-9.85s), so the loop
restarts with it flying in. The trophy is cut out by colour (gold + its black base, inside its box); the blue it
uncovers is copied from clean blue background, and the few px of muzzle behind its handle are inpainted. Ears twitch
by a smooth rotation warp about their bases. Slow push-in. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
BLUE = ((b - r > 40) & (b > 110))

# ---- the trophy -------------------------------------------------------------------------------------------------
box = (xx >= 1185) & (xx <= 1590) & (yy >= 565) & (yy <= 1050)
gold = ((r > 140) & (r - b > 70)).astype(np.uint8)
goldc = cv2.morphologyEx(gold * box.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)).astype(bool)
T = (box & ~BLUE & (goldc | (yy > 905))).astype(np.uint8)
T = cv2.morphologyEx(T, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
cv2.fillPoly(T, [np.int32([(1348, 574), (1400, 574), (1400, 604), (1348, 604)])], 1)   # the dark back rim of the cup
T = (T * (~BLUE | (cv2.dilate(T, np.ones((3, 3), np.uint8)) * 0).astype(bool))).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(T, 8); T = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
_ff = np.pad(1 - T, 1, constant_values=1).astype(np.uint8); _mk = np.zeros((H + 4, W + 4), np.uint8)
cv2.floodFill(_ff, _mk, (0, 0), 0); T = np.maximum(T, _ff[1:-1, 1:-1] * (~BLUE).astype(np.uint8))   # the cup's dark/white reflections
TROPHY = cv2.GaussianBlur(T.astype(np.float32), (0, 0), 0.9)
TC = art * TROPHY[..., None]
TCX, TCY = 1385.0, 805.0                                   # trophy centre (rotation / flight anchor)
# the plate: blue texture copied in from a clean patch of background; the muzzle behind the handle inpainted
hole = cv2.dilate(T, np.ones((9, 9), np.uint8)).astype(bool)
plate = art.copy()
src = np.roll(np.roll(art, 520, 0), 1150, 1)              # shifts clean upper-left blue (x 35-440, y 45-530) onto the box
blue_src = np.roll(np.roll(BLUE, 520, 0), 1150, 1)
use = hole & blue_src
plate[use] = src[use]
rest = (hole & ~use).astype(np.uint8)
if rest.any():
    plate = cv2.inpaint(np.clip(plate, 0, 255).astype(np.uint8), rest * 255, 9, cv2.INPAINT_TELEA).astype(np.float32)
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)[..., None]
plate = art * (1 - fe) + plate * fe

def ease_out(u): u = min(1, max(0, u)); return 1 - (1 - u) ** 3
def ease_in(u): u = min(1, max(0, u)); return u ** 2
def trophy_pose(t):
    """(dx, dy, angle deg, scale) of the trophy relative to its place in the art; None = exactly in place"""
    if t < 0.75:                                           # falling in from above the top right, picking up speed
        u = t / 0.75
        dx = 560 * (1 - u); dy = -1080 * (1 - u * u)          # constant drift right-to-left, gravity downward
        return dx, dy, 320 * (1 - u) ** 1.5, 1.0 + 0.10 * (1 - u)
    if t < 1.15:                                           # caught: a small dip and settle
        u = (t - 0.75) / 0.4
        return 0, 24 * math.sin(math.pi * u) * (1 - u), -4 * math.sin(TAU * u) * (1 - u), 1.0
    if t < 9.30: return None
    u = ease_in((t - 9.30) / 0.55)                         # tossed up and out of frame
    return 420 * u, -1250 * u, -260 * u, 1.0

# ---- ear twitches -------------------------------------------------------------------------------------------------
def blob(pts, grow=25, blur=18):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.int32(pts)], 1)
    m = cv2.dilate(m, np.ones((grow, grow), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), blur)
EARS = [  # (base, tip, region polygon, twitch direction)
    ((1160.0, 255.0), (1105.0, 42.0), [(1080, 55), (1120, 35), (1205, 170), (1205, 260), (1120, 265), (1090, 170)], -1),
    ((1292.0, 232.0), (1398.0, 44.0), [(1255, 185), (1345, 60), (1405, 35), (1420, 90), (1345, 245), (1280, 255)], 1),
]
EARW = []
for base, tip, poly_, sgn in EARS:
    L = math.hypot(tip[0] - base[0], tip[1] - base[1])
    along = ((xx - base[0]) * (tip[0] - base[0]) + (yy - base[1]) * (tip[1] - base[1])) / (L * L)
    EARW.append(np.clip(along, 0, 1.15) * blob(poly_))
def twitch(t):
    v = 0.0
    for t0 in (0.78, 3.6, 6.9):
        for k in range(2):                                  # a quick double flick
            u = (t - t0 - 0.22 * k) / 0.2
            if 0 <= u < 1: v += math.sin(math.pi * u) * (1 - 0.35 * k)
    return v

def frame(t):
    f = art
    tw = twitch(t)
    if tw > 0:
        mx, my = xx.copy(), yy.copy()
        for (base, tip, poly_, sgn), wgt in zip(EARS, EARW):
            a = math.radians(7.0 * tw * sgn) * wgt
            ca, sa = np.cos(-a), np.sin(-a)
            dxp, dyp = xx - base[0], yy - base[1]
            mx = mx + (base[0] + ca * dxp - sa * dyp - xx) * (wgt > 0)
            my = my + (base[1] + sa * dxp + ca * dyp - yy) * (wgt > 0)
        f = cv2.remap(art, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    pose = trophy_pose(t)
    if pose is not None:
        dx, dy, ang, sc = pose
        base_ = plate if tw <= 0 else plate * (1 - TROPHY[..., None]) + f * TROPHY[..., None] * 0 + (f - art + plate) * TROPHY[..., None]
        if tw > 0: base_ = plate + (f - art)                    # ear warp never reaches the trophy box
        M = cv2.getRotationMatrix2D((TCX, TCY), ang, sc); M[0, 2] += dx; M[1, 2] += dy
        ta = cv2.warpAffine(TROPHY, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
        tc = cv2.warpAffine(TC, M, (W, H), flags=cv2.INTER_LINEAR)
        f = base_ * (1 - ta) + tc
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 1150], [0, z, (1 - z) * 560]])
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
