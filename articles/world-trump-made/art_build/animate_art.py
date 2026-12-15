"""World Trump Made art: the half-deflated inflatable globe lets out one more tired breath. In the first second it
sags (squashes down onto its base, spreads a touch wider, centre slumping most) with a soft highlight sliding across
the vinyl, then slowly re-inflates over the rest of the loop. Trump stays a rigid cut-out in front; the whole scene
pushes in a few percent and back (cosine), so the loop is seamless.
Masks: person = rembg u2net_human_seg; globe = not-orange blob minus person.
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
PER = np.array(Image.open('person_matte.png')).astype(np.float32) / 255
UNI = np.array(Image.open('globe_union.png')) > 0
GLB = cv2.GaussianBlur((UNI & (PER < 0.5)).astype(np.float32), (0, 0), 1.0) * (1 - PER)

# background plate: orange paper with the globe + Trump inpainted away (quarter res, it's a smooth gradient)
hole = cv2.dilate((UNI | (PER > 0.1)).astype(np.uint8), np.ones((15, 15), np.uint8))
valid = (1 - hole).astype(np.float32)
def nblur(img, sg):
    v = cv2.GaussianBlur(valid, (0, 0), sg)
    return cv2.GaussianBlur(img * valid[..., None], (0, 0), sg) / np.maximum(v, 1e-4)[..., None]
q = nblur(art, 50)
donor = (art - cv2.GaussianBlur(art, (0, 0), 3))[20:300, 1500:1900]   # clean orange paper grain
tile = np.concatenate([donor, donor[:, ::-1]], 1); tile = np.concatenate([tile, tile[::-1]], 0)
grain = np.tile(tile, (math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1]), 1))[:H, :W]
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 4)[..., None]
hs = hs * (1 - cv2.GaussianBlur(cv2.dilate((PER > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32), (0, 0), 3))[..., None]
PLATE = art * (1 - hs) + (q + grain) * hs   # original pixels kept around Trump, so his edges match the still
# globe texture continued under Trump (only a sliver ever shows as the globe moves)
under = cv2.dilate((PER > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8))
GTEX = cv2.inpaint(art.clip(0, 255).astype(np.uint8), under, 9, cv2.INPAINT_TELEA).astype(np.float32)
GA = cv2.GaussianBlur((UNI).astype(np.float32), (0, 0), 1.0)   # globe alpha incl. the part behind Trump

ys, xs = np.nonzero(UNI & (PER < 0.5))
YB = float(np.percentile(ys, 99.5)); X0, X1 = float(xs.min()), float(xs.max()); CX = (X0 + X1) / 2
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
D = 0.045


def sag(t):
    if t < 0.9:
        x = t / 0.9; return 1 - (1 - x) ** 3 + 0.08 * math.sin(math.pi * x)   # quick slump with a little overshoot
    x = (t - 0.9) / (P - 0.9); return 0.5 + 0.5 * math.cos(math.pi * x)       # slow re-inflate


def frame(t):
    d = D * sag(t)
    u = np.clip((xx - X0) / (X1 - X0), 0, 1)
    sy = 1 - d * (0.55 + 0.45 * np.sin(math.pi * u))              # centre slumps most
    sx = 1 + 0.30 * d
    mx = CX + (xx - CX) / sx; my = YB + (yy - YB) / sy
    gt = cv2.remap(GTEX, mx, my, cv2.INTER_LINEAR); ga = cv2.remap(GA, mx, my, cv2.INTER_LINEAR)
    # vinyl highlight sliding across during the slump
    if t < 1.4:
        ph = t / 1.4; pos = X0 - 200 + (X1 - X0 + 400) * ph
        band = np.exp(-(((xx - pos) + 0.5 * (yy - YB)) / 70.0) ** 2) * math.sin(math.pi * ph) * 0.35
        gt = 255 - (255 - gt) * (1 - band[..., None])
    f = PLATE * (1 - ga[..., None]) + gt * ga[..., None]
    f = f * (1 - PER[..., None]) + art * PER[..., None]
    # slow push-in
    e = 0.5 - 0.5 * math.cos(2 * math.pi * t / P); z = 1 + 0.035 * e
    M = np.float32([[z, 0, 860 * (1 - z)], [0, z, 560 * (1 - z)]])
    return cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.5, 0.9, 5.0, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'wt_test.png')
        Image.fromarray(np.clip(PLATE, 0, 255).astype(np.uint8)).resize((960, 540)).save(S + 'wt_plate.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
