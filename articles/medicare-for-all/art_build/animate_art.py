"""Medicare for All art: a white glint sweeps across the giant pill at 0.1s and 5.1s and finishes in a star
sparkle on its rim, and the blurred hospital hallway drifts behind the two cut-out figures (push-in, one cycle
per loop, so the loop is seamless). The pill itself doesn't move.
Masks: people = rembg u2net_human_seg (includes the hands over the pill); pill = isnet foreground minus people.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
PEOPLE = np.array(Image.open('people_matte.png')).astype(np.float32) / 255
FG = np.array(Image.open('fg_matte.png')).astype(np.float32) / 255

# ---- pill: largest blob of (foreground and not people); fit an ellipse to it
pm = ((FG > 0.5) & (PEOPLE < 0.5)).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(pm, 8)
pm = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
(ecx, ecy), (ea, eb), eang = cv2.fitEllipse(max(cnts, key=len))
PILL = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), 0.8) * (1 - PEOPLE)
# affine: ellipse <-> unit circle (radius R) so the score line turns like a real disc seen at an angle
R = 400.0
th = math.radians(eang)
Rm = np.float32([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
S = np.diag([ea / 2 / R, eb / 2 / R]).astype(np.float32)
A_c2i = Rm @ S                                    # circle coords -> image offset
A_i2c = np.linalg.inv(A_c2i)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
u = A_i2c[0, 0] * (xx - ecx) + A_i2c[0, 1] * (yy - ecy)
v = A_i2c[1, 0] * (xx - ecx) + A_i2c[1, 1] * (yy - ecy)
rad = np.sqrt(u * u + v * v) / R                  # 0 centre .. 1 rim
# face = groove-free base (grey closing removes the dark score line) + detail (the score line and its highlight)
lum = art.mean(2)
base = cv2.morphologyEx(art, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
base = cv2.GaussianBlur(base, (0, 0), 6)
detail = (art - base)
INNER = np.clip((0.90 - rad) / 0.06, 0, 1)        # the score line lives on the flat face, not the bevelled rim
# keep only clean pill face: away from the fingers (so no skin gets carried round) and off the outline
CLEAN = cv2.erode(((PILL > 0.5) & (cv2.dilate((PEOPLE > 0.2).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0)).astype(np.uint8), np.ones((7, 7), np.uint8))
CLEAN = cv2.GaussianBlur(CLEAN.astype(np.float32), (0, 0), 3)
detail *= (INNER * CLEAN)[..., None]


def spun_detail(ang):
    """detail rotated by ang (radians) about the pill centre, in the disc's own plane."""
    c, s = math.cos(ang), math.sin(ang)
    # for each output pixel: circle coords (u,v) -> rotate back -> image coords to sample
    us = c * u + s * v; vs = -s * u + c * v
    mx = (ecx + A_c2i[0, 0] * us + A_c2i[0, 1] * vs).astype(np.float32)
    my = (ecy + A_c2i[1, 0] * us + A_c2i[1, 1] * vs).astype(np.float32)
    return cv2.remap(detail, mx, my, cv2.INTER_CUBIC, borderValue=0)


# ---- background plate: figures removed (hallway is soft, so inpainting at low res is invisible)
FGALL = np.clip(np.maximum(FG, PEOPLE), 0, 1)
hole = cv2.dilate((FGALL > 0.05).astype(np.uint8), np.ones((25, 25), np.uint8))
small = cv2.resize(art, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
hs = cv2.resize(hole, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
bgs = cv2.inpaint(np.clip(small, 0, 255).astype(np.uint8), hs, 9, cv2.INPAINT_TELEA)
bgs = cv2.GaussianBlur(bgs.astype(np.float32), (0, 0), 3)
BG = cv2.resize(bgs, (W, H), interpolation=cv2.INTER_CUBIC)
BG = art * (1 - cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 8)[..., None]) + BG * cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 8)[..., None]
FGA = cv2.GaussianBlur(np.clip(FGALL * 1.15, 0, 1), (0, 0), 0.6)[..., None]

# ---- glint: a soft diagonal band sweeping across the pill face
GL_DIR = np.float32([0.8, -0.6])
gproj = (u * GL_DIR[0] + v * GL_DIR[1]) / R       # -1..1 across the disc


def glint(t):
    out = np.zeros((H, W), np.float32)
    for t0 in (0.1, 5.1):
        k = (t - t0) / 0.75
        if 0 <= k < 1:
            pos = -1.3 + 2.6 * (0.5 - 0.5 * math.cos(math.pi * k))
            band = np.exp(-((gproj - pos) / 0.11) ** 2) + 0.35 * np.exp(-((gproj - pos + 0.22) / 0.05) ** 2)
            out += band * math.sin(math.pi * k) ** 0.6
    return np.clip(out, 0, 1) * PILL


def _rim(cu, cv_):
    return (float(ecx + A_c2i[0, 0] * cu * R + A_c2i[0, 1] * cv_ * R), float(ecy + A_c2i[1, 0] * cu * R + A_c2i[1, 1] * cv_ * R))
# where the glint leaves the disc (upper right), plus a smaller answering twinkle lower left
SPARKS = [(_rim(0.62, -0.62), 0.55, 1.0), (_rim(-0.55, 0.60), 0.75, 0.55)]


def sparkle(t):
    from PIL import ImageDraw
    lay = Image.new('L', (W * 2, H * 2), 0); d = ImageDraw.Draw(lay); hit = False
    for t0 in (0.1, 5.1):
        for (x, y), dt, k in SPARKS:
            q_ = (t - t0 - dt) / 0.6
            if not 0 <= q_ < 1: continue
            s_ = math.sin(math.pi * q_) * 46 * k; w = max(1.5, s_ * 0.12); cx, cy = x * 2, y * 2; hit = True
            d.polygon([(cx, cy - 2 * s_), (cx + w, cy - w), (cx + 2 * s_, cy), (cx + w, cy + w), (cx, cy + 2 * s_),
                       (cx - w, cy + w), (cx - 2 * s_, cy), (cx - w, cy - w)], fill=255)
    return np.asarray(lay.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255 if hit else None


def frame(t):
    # hallway: slow push + drift, one full cycle per loop
    e = 0.5 - 0.5 * math.cos(TAU * t / P)
    z = 1.0 + 0.05 * e
    Mz = np.float32([[z, 0, (1 - z) * 980 - 18 * e], [0, z, (1 - z) * 520]])
    bg = cv2.warpAffine(BG, Mz, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    f = bg * (1 - FGA) + art * FGA
    g = glint(t)
    if g.any():
        f = 255 - (255 - f) * (1 - 0.9 * g[..., None])
    sp = sparkle(t)
    if sp is not None:
        f = 255 - (255 - f) * (1 - np.clip(sp + cv2.GaussianBlur(sp, (0, 0), 7) * 0.9, 0, 1)[..., None] * np.array([1, 0.98, 0.92], np.float32))
    return f


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.45, 2.5, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'm4a_test.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
