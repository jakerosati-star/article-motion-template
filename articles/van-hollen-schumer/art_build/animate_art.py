"""Van Hollen/Schumer art: Van Hollen leans in on the empty Senate lectern: he scales up and edges left toward it
(easing in over ~3s from 0.1s, holding, easing back by the loop point), casting a soft shadow, while the yellow
circle behind pulses outward in rings. He only ever grows and moves left from where he stands, so the area he
uncovers on the right is the yellow circle and paper, rebuilt by inpainting. Cut-out by cutout.py (AI person
model). Frame 0 = the art. Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
VH = np.array(Image.open('vh.png')).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
hole = cv2.dilate((VH > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8))
# behind him: the yellow circle (centre 982,686, r 697) on paper; rebuild exactly as circle-or-paper with the
# paper's speckle borrowed from the visible paper
r_ = np.sqrt((xx - 1010.8) ** 2 + (yy - 682.4) ** 2)   # circle fitted to its outer arc
YEL = np.median(art[(r_ < 600) & (hole == 0) & (art[..., 2] < 140)].reshape(-1, 3), 0)
PAP = np.median(art[(r_ > 670) & (hole == 0) & (art.mean(2) > 200)].reshape(-1, 3), 0)
inside = np.clip((630.8 - r_) / 1.5 + 0.5, 0, 1)[..., None]
plate_fill = YEL * inside + PAP * (1 - inside)
plate = np.where((hole > 0)[..., None], plate_fill, art)
fe = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]
plate = art * (1 - fe) + plate * fe
VHC = art * VH[..., None]
ys, xs = np.where(VH > 0.5); AX, AY = float(xs.mean()), float(ys.max())   # scale about his base

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def amt(t): return ease((t - 0.1) / 3.0) * (1 - ease((t - 7.4) / 2.4))
CIRC = (r_ < 630.8).astype(np.float32)

def frame(t):
    a = amt(t)
    f = plate.copy() if a > 0 else art.copy()
    # pulse rings across the circle (only inside it, screen-lightened)
    for t0 in (0.3, 3.5, 6.7):
        u = (t - t0) / 1.6
        if 0 <= u < 1:
            ring = np.exp(-((r_ - 631 * u) / 40) ** 2) * (1 - u) * 0.35 * CIRC
            f = 255 - (255 - f) * (1 - ring[..., None])
    if a > 0:
        s = 1 + 0.06 * a; dx = -45 * a
        M = np.float32([[s, 0, (1 - s) * AX + dx], [0, s, (1 - s) * AY]])
        al = cv2.warpAffine(VH, M, (W, H))[..., None]; c = cv2.warpAffine(VHC, M, (W, H), flags=cv2.INTER_CUBIC)
        sh = cv2.GaussianBlur(al[..., 0], (0, 0), 30)[..., None] * 0.18 * a
        f = f * (1 - np.roll(sh, 16, 1) * (1 - al))
        f = f * (1 - al) + c
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1 + 0.03 * e
    Mz = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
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
