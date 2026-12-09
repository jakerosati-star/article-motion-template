"""It is a privilege to do this work (JVL members' note): the article card art is the piece's own two photos.
The Early Days (2018): five people in a conference room, with a slow push-in. At 2.0s a Bulwark-red band wipes left to
right and reveals The Current Team (December 2026), a full room, which pans slowly across the panorama. At 9.2–9.9s it
crossfades back to 2018 so the loop is seamless. A small label in the corner names each photo.
Run from art_build/. Writes ../art_loop.mp4 and ../art_still.jpg"""
import math, subprocess, sys, os
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, '../../..')
from render_card import font, text_img

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
RED = np.array([228, 0, 43], np.float32)
A = np.array(Image.open('team_2018.jpg').convert('RGB')).astype(np.float32)   # 2877x1273
B = np.array(Image.open('team_2026.jpg').convert('RGB')).astype(np.float32)   # 5712x2168

def view(img, cx, cy, s, w=W, h=H):
    """a w x h view of img: crop height = img height / s, centred on (cx, cy), clamped inside the image"""
    ih, iw = img.shape[:2]; ch = ih / s; cw = ch * w / h
    if cw > iw: cw = iw; ch = cw * h / w
    x0 = min(max(cx - cw / 2, 0), iw - cw); y0 = min(max(cy - ch / 2, 0), ih - ch)
    M = np.float32([[w / cw, 0, -x0 * w / cw], [0, h / ch, -y0 * h / ch]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_AREA if w / cw < 1 else cv2.INTER_CUBIC)

def ease(u): u = min(1, max(0, u)); return u * u * (3 - 2 * u)
def label(txt):
    t = text_img(txt, font(700, 100, 30), (255, 255, 255)); bb = t.getchannel('A').getbbox()
    box = Image.new('RGBA', (bb[2] - bb[0] + 36, bb[3] - bb[1] + 24), (228, 0, 43, 255))
    box.alpha_composite(t, (18 - bb[0], 12 - bb[1])); return box
LA, LB = label('THE EARLY DAYS · 2018'), label('THE CURRENT TEAM · DECEMBER 2026')
def put_label(f, lab, alpha):
    if alpha <= 0: return f
    im = Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)).convert('RGBA')
    l = lab.copy(); l.putalpha(l.getchannel('A').point(lambda v: int(v * alpha)))
    im.alpha_composite(l, (60, H - 60 - l.height)); return np.asarray(im.convert('RGB')).astype(np.float32)

def frame_2018(t, s=None):
    s = s if s is not None else 1.0 + 0.04 * ease(t / 2.0)
    return view(A, 1440, 640, s)
def frame_2026(t):
    u = ease((t - 2.0) / 7.2)
    return view(B, 1930 + 1850 * u, 1084, 1.04 - 0.04 * u)

def frame(t):
    if t < 2.0: return put_label(frame_2018(t), LA, 1.0)
    if t < 2.6:                                                    # red band wipes in 2026
        u = ease((t - 2.0) / 0.6); x = int(-80 + (W + 160) * u)
        f = frame_2018(2.0).copy(); b = frame_2026(t)
        f[:, :max(0, x)] = b[:, :max(0, x)]
        f[:, max(0, x - 40):max(0, min(W, x))] = RED
        return put_label(f, LB if x > W * 0.5 else LA, 1.0)
    if t < 9.2: return put_label(frame_2026(t), LB, 1.0)
    u = ease((t - 9.2) / 0.7)                                      # back to 2018 for the loop
    f = frame_2026(t) * (1 - u) + frame_2018(0, 1.0) * u
    f = put_label(f, LB, 1 - u); return put_label(f, LA, u)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        for t in map(float, sys.argv[1:]): Image.fromarray(np.clip(frame(t), 0, 255).astype(np.uint8)).save(f'_t{t:.2f}.png')
        sys.exit()
    Image.fromarray(np.clip(frame(0), 0, 255).astype(np.uint8)).save('../art_still.jpg', quality=92)
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
