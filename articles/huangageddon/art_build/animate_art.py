"""Huangageddon art: the blast keeps burning. Inside the fireball and cloud only, the flame texture churns upward (a
gentle warp from scrolling noise, strongest deep in the cloud and fading to nothing at its outline, so the cloud's
shape stays put); the bright flame flickers; its orange light pulses onto the circuit board and the top of Huang's
head; embers drift up out of the blast. Short electric buzzes crackle along the circuit board's traces (bright
flickering streaks that run a little way along the board's rows or columns and die out), behind the blast and never
on Huang. Huang and the board never move. Slow push-in. Seamless 10s loop.
Cloud mask: warm pixels (incl. the dark smoke) + the flame column above the cut rim of his head (an ellipse).
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
CLOUD = np.load('cloud.npy').astype(np.uint8)
CLOUD = np.maximum(CLOUD, cv2.morphologyEx(CLOUD, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)) * (yy < 600).astype(np.uint8))
# fill holes, including ones that open onto the top edge (the cloud runs off the top of the frame)
_cp = np.vstack([np.ones((2, W), np.uint8), CLOUD])
_ff = np.pad(1 - _cp, ((0, 1), (1, 1)), constant_values=1).astype(np.uint8); _mk = np.zeros((_ff.shape[0] + 2, _ff.shape[1] + 2), np.uint8)
cv2.floodFill(_ff, _mk, (0, _ff.shape[0] - 1), 0); CLOUD = np.maximum(CLOUD, _ff[2:-1, 1:-1])
CLOUD = (CLOUD * (1 - (np.load('head.npy') > 0))).astype(np.uint8)
HEAD = np.load('head.npy').astype(np.float32)
# warp weight: grows with distance inside the cloud (0 at its edge, 1 from ~45px in); the cloud's top edge is the
# frame edge, which is not a boundary
_c = np.pad(CLOUD, ((1, 0), (0, 0)), constant_values=1)[:-1] if False else CLOUD
_cpad = np.vstack([np.ones((60, W), np.uint8), CLOUD])
DIST = cv2.distanceTransform(_cpad, cv2.DIST_L2, 5)[60:]
WARPW = np.clip(DIST / 45.0, 0, 1) ** 1.5
lum = art.mean(2)
FLAME = cv2.GaussianBlur(np.clip((lum - 120) / 100, 0, 1) * CLOUD, (0, 0), 2)      # the bright flame

def tnoise(s, seed):
    """smooth noise that tiles vertically with period H, so it can scroll and loop"""
    r = np.random.default_rng(seed); z = r.random((H // s, W // s + 3)).astype(np.float32)
    big = cv2.resize(np.vstack([z, z, z]), (W + 3 * s, 3 * H), interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), s / 3, borderType=cv2.BORDER_REFLECT)
    return big[H:2 * H, s:s + W] - 0.5
NX1, NY1 = tnoise(90, 1), tnoise(90, 2)
NX2, NY2 = tnoise(40, 3), tnoise(40, 4)
FL = tnoise(60, 5)

# glow: the board around the blast, and the top of his head under the column
GLOWB = cv2.GaussianBlur(CLOUD.astype(np.float32), (0, 0), 70) * (1 - CLOUD) * (1 - HEAD)
_top = np.clip(1 - (yy - 760) / 160, 0, 1) * HEAD * (np.abs(xx - 1020) < 300)
GLOWH = cv2.GaussianBlur(_top, (0, 0), 4)

# embers
rng = np.random.default_rng(7); NE = 70
E_X = rng.uniform(250, 1750, NE); E_Y0 = rng.uniform(250, 760, NE); E_PH = rng.uniform(0, 1, NE)
E_K = rng.integers(1, 3, NE); E_V = rng.uniform(220, 520, NE); E_SW = rng.uniform(8, 30, NE); E_SZ = rng.uniform(2.6, 5.2, NE)
def embers(t):
    lay = Image.new('L', (W * 2, H * 2), 0); d = ImageDraw.Draw(lay)
    for i in range(NE):
        u = (t / P * E_K[i] + E_PH[i]) % 1
        life = P / E_K[i]
        y = E_Y0[i] - E_V[i] * u * life * 0.35
        x = E_X[i] + E_SW[i] * math.sin(TAU * 2 * u + i)
        br = math.sin(math.pi * u) * (0.7 + 0.3 * math.sin(TAU * 9 * u + i))
        if y < -10 or br <= 0: continue
        s = E_SZ[i] * 2
        d.ellipse([x * 2 - s, y * 2 - s, x * 2 + s, y * 2 + s], fill=int(255 * br))
    return np.asarray(lay.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255

# ---- electrical buzzes on the board ------------------------------------------------------------------------------
BOARD = ((1 - cv2.dilate(CLOUD, np.ones((25, 25), np.uint8))) * (1 - cv2.dilate((HEAD > 0).astype(np.uint8), np.ones((25, 25), np.uint8)))).astype(np.float32)
_hp = lum - cv2.GaussianBlur(lum, (0, 0), 4)
TRACE = np.clip((_hp - 3) / 12, 0, 1)
TRACE = np.maximum(TRACE, np.clip((art[..., 0] - 140) / 60, 0, 1) * (art[..., 2] < 120))   # gold pads/pins
TRACE = cv2.GaussianBlur(cv2.dilate(TRACE, np.ones((3, 3), np.uint8)) * BOARD, (0, 0), 0.8)
TRACE = np.clip(0.35 + TRACE, 0, 1) * BOARD                         # the arc lights the board itself a little too
_br = np.random.default_rng(13)
BUZZ = []                                           # (t0, horizontal?, lane centre, start, length, dir, width)
for i in range(16):
    hz = bool(_br.integers(0, 2))
    t0 = (i * P / 16 + _br.uniform(0, 0.4)) % P
    lane = _br.uniform(420, 1060) if hz else _br.uniform(20, 1900)
    if not hz and 650 < lane < 1350: lane = _br.choice([_br.uniform(20, 640), _br.uniform(1360, 1900)])
    start = _br.uniform(0, 1700) if hz else _br.uniform(420, 900)
    BUZZ.append((t0, hz, lane, start, _br.uniform(220, 520), 1 if _br.random() < 0.5 else -1, _br.uniform(10, 22)))
BUZZ = [(0.15, True, 905.0, 40.0, 560.0, 1, 18.0), (0.25, False, 1740.0, 560.0, 420.0, 1, 16.0)] + BUZZ   # an early pair
_fl = np.random.default_rng(14).random(N * 2)
def buzz(t):
    out = np.zeros((H, W), np.float32)
    for k, (t0, hz, lane, start, length, dr, wd) in enumerate(BUZZ):
        u = ((t - t0) % P) / 0.45
        if not 0 <= u < 1: continue
        along, across = (xx, yy) if hz else (yy, xx)
        head = start + dr * length * u
        d = (head - along) * dr                                  # > 0 behind the head
        trail = np.where((d >= 0) & (d < 200), np.exp(-d / 70), 0) + 1.4 * np.exp(-(d / 12) ** 2)
        lanew = np.exp(-((across - lane) / wd) ** 2) * (1 + 0.6 * np.sin(along / 9 + k * 7.1) ** 8)   # jagged
        i = int(round(t * FPS)) % N
        crackle = 0.45 + 0.75 * _fl[(i + 31 * k) % (N * 2)]     # frame-to-frame flicker
        out += trail * lanew * crackle * math.sin(math.pi * u) ** 0.5
    return out

def frame(t):
    sy1 = int(round(t / P * H)) % H; sy2 = int(round(t / P * H * 2)) % H       # 1 and 2 full scrolls per loop
    nx = np.roll(NX1, -sy1, 0) * 14 + np.roll(NX2, -sy2, 0) * 7
    ny = np.roll(NY1, -sy1, 0) * 14 + np.roll(NY2, -sy2, 0) * 7 + 4.0          # a little upward drift
    mx = xx - nx * WARPW; my = yy + ny * WARPW
    f = cv2.remap(art, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = f * CLOUD[..., None] + art * (1 - CLOUD[..., None])
    # flicker: whole blast pulses + local flicker scrolling up through the bright flame
    pulse = 0.5 + 0.5 * math.sin(TAU * t * 11 / P) * 0.6 + 0.4 * math.sin(TAU * t * 27 / P + 1.0) * 0.4   # whole cycles per loop
    loc = np.roll(FL, -int(round(t / P * H * 3)) % H, 0)
    fk = np.clip(0.10 + 0.22 * pulse + 0.6 * loc, 0, 0.5) * FLAME
    f = 255 - (255 - f) * (1 - fk[..., None] * np.array([1.0, 0.85, 0.55], np.float32))
    # orange light on the board and his head
    gl = (0.30 + 0.22 * pulse)
    org = np.array([1.0, 0.55, 0.15], np.float32)
    f = 255 - (255 - f) * (1 - np.clip(gl * 1.1 * GLOWB, 0, 1)[..., None] * org)
    f = 255 - (255 - f) * (1 - np.clip(gl * 0.9 * GLOWH, 0, 1)[..., None] * org)
    bz = np.clip(buzz(t), 0, 1.4) * TRACE
    bglow = cv2.GaussianBlur(bz, (0, 0), 5) * BOARD
    elec = np.array([0.55, 0.85, 1.0], np.float32)
    core = np.clip(bz - 0.55, 0, 1) * 2                                                  # white-hot centre
    f = 255 - (255 - f) * (1 - np.clip(1.2 * bz + 1.6 * bglow, 0, 1)[..., None] * elec)
    f = f + (255 - f) * np.clip(core, 0, 1)[..., None]
    em = embers(t)
    glow = cv2.GaussianBlur(em, (0, 0), 7) * 2.4
    f = 255 - (255 - f) * (1 - np.clip(glow, 0, 1)[..., None] * np.array([1.0, 0.6, 0.2], np.float32))
    f = f * (1 - em[..., None]) + np.array([255, 225, 150], np.float32) * em[..., None]
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.045 * e
    Mz = np.float32([[z, 0, (1 - z) * 1000], [0, z, (1 - z) * 600]])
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
