"""Doors That Locked Behind Us art: at 0.10s (and again, lighter, at 5.0s) the padlock swings hard on the bolt and settles, and a glint runs along Trump's key.
Slow push-in. The padlock body (traced) rotates about the top of its shackle, where it hangs on the bolt; the slivers
it uncovers come from a plate inpainted from a wide margin. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lum = art.mean(2); sat = art.max(2) - art.min(2)

def poly(pts, S=4):
    m = np.zeros((H * S, W * S), np.uint8); cv2.fillPoly(m, [np.int32([(x * S, y * S) for x, y in pts])], 255, cv2.LINE_AA)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

# the padlock body (traced). It swings about the top of the body, where the shackle enters it, so the shackle itself
# (in front of the bolt, hard to cut cleanly) stays put and only thin slivers at the body's sides are ever uncovered
LOCK = cv2.GaussianBlur(poly([(300, 713), (560, 758), (517, 988), (251, 964)]), (0, 0), 1.1)   # soft edge: no stair-step shimmer
PIV = (420.0, 735.0)
hole = cv2.dilate((LOCK > 0.01).astype(np.uint8), np.ones((21, 21), np.uint8))
plate = cv2.inpaint(art.astype(np.uint8), hole * 255, 12, cv2.INPAINT_TELEA).astype(np.float32)
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
plate = art * (1 - fe) + plate * fe
LOCKC = art * LOCK[..., None]
REST = plate * (1 - LOCK[..., None]) + LOCKC              # layers at rest (same warp path as frame)
_M0 = cv2.getRotationMatrix2D(PIV, 0.0, 1.0)
REST = plate * (1 - cv2.warpAffine(LOCK, _M0, (W, H), flags=cv2.INTER_LINEAR)[..., None]) + cv2.warpAffine(LOCKC, _M0, (W, H), flags=cv2.INTER_LINEAR)
# the key's shape: shaft + round bow, minus the hole in the bow and Trump's hand (skin), kept to silver pixels
_k = np.zeros((H, W), np.uint8)
cv2.rectangle(_k, (1170, 365), (1352, 412), 1, -1); cv2.circle(_k, (1424, 386), 60, 1, -1); cv2.circle(_k, (1459, 383), 16, 0, -1)
_skin = (art[..., 0] - art[..., 2] > 22).astype(np.uint8)
_k = _k * (1 - cv2.dilate(_skin, np.ones((5, 5), np.uint8))) * (lum > 60)
KEY = cv2.GaussianBlur(_k.astype(np.float32), (0, 0), 1.0)

SLAMS = ((0.10, 1.0), (5.0, 0.6))
def shake(t):
    dx = dy = 0.0
    for t0, k in SLAMS:
        u = t - t0
        if 0 <= u < 0.6:
            e = math.exp(-u * 9) * k
            dx += 9 * e * math.sin(TAU * 11 * u); dy += 6 * e * math.sin(TAU * 13 * u + 1.3)
    return dx, dy
def swing(t):                                    # degrees; damped pendulum kicked by each slam
    a = 0.0
    for t0, k in SLAMS:
        u = t - t0
        if u >= 0:                                 # fades to exactly still by 3.6s, so the lock rests (no sub-pixel jitter)
            env = 1 - min(1.0, max(0.0, (u - 2.2) / 1.4)) ** 2 * (3 - 2 * min(1.0, max(0.0, (u - 2.2) / 1.4)))
            if u < 3.6: a += 7.5 * k * math.exp(-u / 1.8) * math.sin(TAU * u / 1.1) * env
    return a
def glint(t):
    g = np.zeros((H, W), np.float32)
    for t0 in (0.35, 5.35):
        u = (t - t0) / 0.9
        if 0 <= u < 1:
            pos = 1150 + 380 * u
            g += np.exp(-(((xx - pos) + 0.5 * (yy - 390)) / 16) ** 2) * math.sin(math.pi * u) ** 0.6
    return g * KEY

def frame(t):
    a = swing(t)
    # always composited the same way (the lock over a plate with no lock in it), even at rest: switching between the
    # untouched art and the composite as the swing passed zero was the flicker; a difference trick left a ghost outline
    M = cv2.getRotationMatrix2D(PIV, a, 1.0)
    la = cv2.warpAffine(LOCK, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    lc = cv2.warpAffine(LOCKC, M, (W, H), flags=cv2.INTER_LINEAR)
    f = plate * (1 - la) + lc
    g = glint(t)
    if g.max() > 0:                                               # a hard white flash of light along the key
        f = f + (255 - f) * np.clip(g, 0, 1)[..., None]
        bloom = cv2.GaussianBlur(g, (0, 0), 9)
        f = 255 - (255 - f) * (1 - (0.5 * bloom)[..., None] * np.array([1, 0.97, 0.88], np.float32))
    dx, dy = 0.0, 0.0                                            # no slam shake: the swing carries it
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.015 + 0.04 * e
    cx, cy = 900, 560
    Mz = np.float32([[z, 0, (1 - z) * cx + dx], [0, z, (1 - z) * cy + dy]])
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
