"""2028 Dem primary 'stuck on maybe' art: a slow push-in only (the title panel carries the rest of the motion).
Zooms in ~5% toward the three of them and eases back by the loop point, so it loops seamlessly.
(The earlier hesitant-steps version is kept as animate_art_people_steps_unused.py.)
Run from art_build/. Writes ../art_loop.mp4"""
import math, subprocess
import numpy as np, cv2
from PIL import Image

W, H = 1920, 1080; P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
art = np.array(Image.open('still_1920.png').convert('RGB')).astype(np.float32)
CX, CY = 1150.0, 560.0

def frame(t):
    e = 0.5 - 0.5 * math.cos(TAU * t / P); z = 1.0 + 0.05 * e
    M = np.float32([[z, 0, (1 - z) * CX], [0, z, (1 - z) * CY]])
    return cv2.warpAffine(art, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

if __name__ == '__main__':
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', '../art_loop.mp4'], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.clip(frame(i / FPS), 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()
