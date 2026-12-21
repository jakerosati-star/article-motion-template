"""Rubio ascendant art: in the first 1.2s Rubio's cut-out grows ~4.5% about the hand he rests on the podium, so he
rises and looms (then keeps creeping up to ~7.5% until 7.5s); Vance shrinks ~6% toward the bottom of frame and bows his head ~10° in shame at the same time; a glint sweeps the presidential seal (0.2s).
Both ease back over the last 2.5s (with a second seal glint at 5s), so the loop is seamless. Cut-outs are moved
rigidly, never warped. Masks: people = rembg u2net_human_seg (split at Vance's reaching hand); podium + mics =
not-blue minus people; the blue paper behind is rebuilt (smooth colour + tiled paper grain).
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess, sys
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS)
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
PEO = np.array(Image.open('people_matte.png')).astype(np.float32) / 255
r, g, b = art[..., 0], art[..., 1], art[..., 2]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
BLUE = ((b - r > 40) & (b > 120)).astype(np.float32)
FG = cv2.GaussianBlur(1 - cv2.morphologyEx(BLUE, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), (0, 0), 0.8)
vance_side = (xx < 1078) & ~((xx > 940) & (yy > 720))           # Vance + his reaching hand; Rubio's arm reaches to the podium
PBOX = (xx > 380) & (xx < 1235) & (yy > 625)                    # podium + mic stands
PD = cv2.GaussianBlur(cv2.dilate((PEO > 0.3).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5)
POD = FG * PBOX * (1 - PD) * (1 - (PEO > 0.5) * 1.0)
RUB = np.clip(FG * PD * (~vance_side) * (xx > 930) - POD, 0, 1)   # whole not-blue edge, so no fringe is left behind
VAN = np.clip(FG * PD * vance_side - POD, 0, 1)
# plate: blue paper without the figures
hole = cv2.dilate((FG > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8)); valid = 1 - hole.astype(np.float32)
def nblur(img, sg):
    v = cv2.GaussianBlur(valid, (0, 0), sg); return cv2.GaussianBlur(img * valid[..., None], (0, 0), sg) / np.maximum(v, 1e-4)[..., None]
low = nblur(art, 60)
donor = (art - cv2.GaussianBlur(art, (0, 0), 3))[20:260, 1450:1900]
tile = np.concatenate([donor, donor[:, ::-1]], 1); tile = np.concatenate([tile, tile[::-1]], 0)
grain = np.tile(tile, (math.ceil(H / tile.shape[0]), math.ceil(W / tile.shape[1]), 1))[:H, :W]
hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
PLATE = art * (1 - hs) + (low + grain) * hs
ANCH = np.float32([1000, 850])
VANC = np.float32([560, 1080])                  # bottom of Vance's torso
SEAL = np.float32([800, 940]); SR = 128
NAPE = np.float32([312, 292])                   # back of Vance's neck: the head bows around it
cut = 280 + (xx - 300) * (105 / 180)            # collar line from the nape to under the beard
HEADM = cv2.GaussianBlur(((yy < cut) & (xx < 640)).astype(np.float32), (0, 0), 1.5)
VHEAD = VAN * HEADM
NECK = cv2.GaussianBlur(((yy < cut + 2) & (yy > cut - 34) & (xx < 640)).astype(np.float32), (0, 0), 3)
VBODY = np.clip(VAN * (1 - HEADM) + VAN * NECK, 0, 1)   # static neck strip under the bowing head


def ease(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)


def amt(t):                                      # fast rise in 1.2s, keeps rising slowly to 7.5s, eases back
    if t < 1.2: return ease(t / 1.2)
    if t < 7.5: return 1 + 0.7 * (t - 1.2) / 6.3
    return 1.7 * (1 - ease((t - 7.5) / 2.5))


def head_amt(t):                                # Vance's head drops just after Rubio starts rising
    return ease((t - 0.5) / 1.3) if t < 7.5 else 1 - ease((t - 7.5) / 2.3)


def to3(M): return np.vstack([M, [0, 0, 1]]).astype(np.float32)


def layer(M, img, a):
    return cv2.warpAffine(img * a[..., None], M, (W, H), flags=cv2.INTER_LINEAR), cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)


def over(f, li, la): return f * (1 - la[..., None]) + li


def frame(t):
    k = amt(t % P)
    f = PLATE.copy()
    sv = 1 - 0.06 * k                               # Vance shrinks toward his base
    Mv = np.float32([[sv, 0, VANC[0] * (1 - sv)], [0, sv, VANC[1] * (1 - sv)]])
    f = over(f, *layer(Mv, art, VBODY))
    R = cv2.getRotationMatrix2D((float(NAPE[0]), float(NAPE[1])), -10 * head_amt(t % P), 1.0)   # head bows (clockwise)
    f = over(f, *layer((to3(Mv) @ to3(R))[:2], art, VHEAD))
    s = 1 + 0.045 * k
    f = over(f, *layer(np.float32([[s, 0, ANCH[0] * (1 - s)], [0, s, ANCH[1] * (1 - s)]]), art, RUB))
    f = over(f, art * POD[..., None], POD)
    for t0 in (0.2, 5.0):                         # seal glint
        ph = (t % P - t0) / 0.7
        if 0 <= ph < 1:
            pos = -SR * 1.3 + 2.6 * SR * ph
            d = ((xx - SEAL[0]) + (yy - SEAL[1])) / 1.414 - pos
            inside = np.clip((SR - np.hypot(xx - SEAL[0], yy - SEAL[1])) / 3, 0, 1)
            band = np.exp(-(d / 18) ** 2) * inside * math.sin(math.pi * ph) * 0.85
            f = 255 - (255 - f) * (1 - band[..., None])
    return f


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-0/s/060870965322/scratchpad/'
        fr = [np.clip(frame(t), 0, 255).astype(np.uint8) for t in (0.0, 0.5, 1.5, 5.3, 10.0)]
        print('seam', np.abs(fr[0].astype(float) - fr[-1]).max(), 'static err', np.abs(fr[0].astype(float) - art).mean())
        Image.fromarray(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:4])])).resize((1920, 1080)).save(S + 'ra_test.png')
        v = art * 0.4; v[..., 0] += 150 * RUB; v[..., 1] += 150 * VAN; v[..., 2] += 150 * POD
        Image.fromarray(v.clip(0, 255).astype(np.uint8)).resize((960, 540)).save(S + 'ra_masks.png')
        sys.exit()
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
