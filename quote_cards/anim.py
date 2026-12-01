"""Animated pull-quote cards: a 10s loop built from the same layout as the static cards (quote_card.py records
each element as its own layer). Timeline, A2 and B2 alike:
  0.10-0.50  the black rule draws across (down, on the 16:9 A2)        (A2)
  0.35-0.65  the round author photo pops in                               (B2)
  0.40-0.70  the name tag slides out of the rule / unrolls from the left
  0.55-0.90  the logo rises into place above it
  0.45-0.80  the quote mark pops in with a little overshoot
  0.65-      the quote rises in line by line (0.11s apart)
  then       the highlight sweeps through the key phrase, word colour wiping left to right
  9.35-9.85  everything but the photo and panel fades out, so the loop restarts cleanly
The A2 photo has a slow push-in that returns by the loop point.
Usage: python3 anim.py <card.json> [--formats 4x5,1x1] [--layouts A2,B2] [--still t1,t2,...]"""
import os, sys, json, math, subprocess
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import quote_card as Q

P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi
def clamp(x): return max(0.0, min(1.0, x))
def eoc(u): u = clamp(u); return 1 - (1 - u) ** 3
def eob(u, s=1.9): u = clamp(u) - 1; return 1 + (s + 1) * u ** 3 + s * u ** 2
def ramp(t, t0, d): return clamp((t - t0) / d)
OUT0, OUTD = 9.35, 0.5

def merge_roles(scene):
    """one cropped RGBA image per role, with its position"""
    W, H = scene.size; roles = {}
    for role, im, xy in scene.layers:
        roles.setdefault(role, []).append((im, xy))
    out = {}
    for role, items in roles.items():
        x0 = min(xy[0] for im, xy in items); y0 = min(xy[1] for im, xy in items)
        x1 = max(xy[0] + im.width for im, xy in items); y1 = max(xy[1] + im.height for im, xy in items)
        c = Image.new('RGBA', (x1 - x0, y1 - y0), (0, 0, 0, 0))
        for im, xy in items: c.alpha_composite(im, (xy[0] - x0, xy[1] - y0))
        out[role] = (c, (x0, y0))
    return out

def with_alpha(im, a):
    if a >= 1: return im
    im = im.copy(); im.putalpha(im.getchannel('A').point(lambda v: int(v * a))); return im

def scaled(im, xy, s, anchor=None):
    """scale an element about its centre (or anchor, in canvas coords)"""
    if abs(s - 1) < 1e-3: return im, xy
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    ax, ay = anchor if anchor else (xy[0] + im.width / 2, xy[1] + im.height / 2)
    return im.resize((w, h), Image.LANCZOS), (round(ax - (ax - xy[0]) * s), round(ay - (ay - xy[1]) * s))

class Card:
    def __init__(self, scene):
        self.W, self.H = scene.size; self.bg = scene.bg; self.meta = getattr(scene, 'meta', {})
        self.R = merge_roles(scene)
        self.lines = sorted({r[1] for r in self.R if isinstance(r, tuple)})
        self.hi_lines = sorted(r[1] for r in self.R if isinstance(r, tuple) and r[0] == 'hi')
        self.has_photo = 'photo' in self.R
        last_hi = max(self.hi_lines) if self.hi_lines else 0
        self.t_line = lambda n: 0.65 + 0.11 * n
        self.t_hi = self.t_line(last_hi) + 0.55

    def frame(self, t):
        c = Image.new('RGBA', (self.W, self.H), self.bg)
        out = 1 - eoc(ramp(t, OUT0, OUTD))                          # global fade-out of the overlay elements
        R = self.R
        if 'photo' in R:                                            # slow push-in, back by the loop point
            im, xy = R['photo']; z = 1 + 0.05 * (0.5 - 0.5 * math.cos(TAU * t / P))
            big = im.resize((round(im.width * z), round(im.height * z)), Image.LANCZOS)
            ox, oy = (big.width - im.width) // 2, round((big.height - im.height) * 0.4)
            c.alpha_composite(big.crop((ox, oy, ox + im.width, oy + im.height)), xy)
        if 'panel' in R: c.alpha_composite(*R['panel'])
        if 'rule' in R:                                             # draws across (or down)
            im, xy = R['rule']; p = eoc(ramp(t, 0.10, 0.40))
            if p > 0:
                cr = im.crop((0, 0, max(1, round(im.width * p)), im.height)) if im.width >= im.height else \
                     im.crop((0, 0, im.width, max(1, round(im.height * p))))
                c.alpha_composite(with_alpha(cr, out), xy)
        if 'avatar' in R:
            im, xy = R['avatar']; u = ramp(t, 0.35, 0.30)
            if u > 0:
                a, b = scaled(im, xy, max(0.01, eob(u)))
                c.alpha_composite(with_alpha(a, min(1, u * 3) * out), b)
        if 'tag' in R:                                              # unrolls from its left edge
            im, xy = R['tag']; p = eoc(ramp(t, 0.40, 0.30))
            if p > 0: c.alpha_composite(with_alpha(im.crop((0, 0, max(1, round(im.width * p)), im.height)), out), xy)
        if 'logo' in R:
            im, xy = R['logo']; u = eoc(ramp(t, 0.55, 0.35))
            if u > 0: c.alpha_composite(with_alpha(im, u * out), (xy[0], round(xy[1] + 24 * (1 - u))))
        if 'qmark' in R:
            im, xy = R['qmark']; u = ramp(t, 0.45, 0.35)
            if u > 0:
                a, b = scaled(im, xy, 0.4 + 0.6 * eob(u))
                c.alpha_composite(with_alpha(a, min(1, u * 3) * out), b)
        for n in self.lines:                                       # quote rises in, line by line
            u = eoc(ramp(t, self.t_line(n), 0.45))
            if u <= 0: continue
            dy = round(30 * (1 - u)); al = u * out
            for kind in ('line', 'hiplain'):
                if (kind, n) in R:
                    im, xy = R[(kind, n)]; c.alpha_composite(with_alpha(im, al), (xy[0], xy[1] + dy))
            if ('hi', n) in R:                                      # the highlight wipes through, line after line
                k = self.hi_lines.index(n); p = eoc(ramp(t, self.t_hi + 0.28 * k, 0.35))
                if p > 0:
                    im, xy = R[('hi', n)]
                    c.alpha_composite(with_alpha(im.crop((0, 0, max(1, round(im.width * p)), im.height)), al), (xy[0], xy[1] + dy))
        return c.convert('RGB')

def render(card, path):
    W, H = card.W, card.H
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.asarray(card.frame(i / FPS)).tobytes())
    enc.stdin.close(); enc.wait()

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1].split(',') if k in sys.argv else d
    fmts = arg('--formats', cfg.get('formats', Q.FORMATS)); lays = arg('--layouts', ['A2', 'B2'])
    stills = [float(v) for v in arg('--still', [])]
    out = os.path.join(base, cfg.get('out', 'card'))
    a2v = next((L.split('-', 1)[1] for L in cfg.get('layouts', []) if L.startswith('A2')), 'poster+logotop')
    for L in lays:
        for fm in fmts:
            card = Card(Q.A2(cfg, a2v, fm) if L == 'A2' else Q.A3(cfg, fm) if L == 'A3' else Q.B2(cfg, fm))
            if stills:
                for t in stills: card.frame(t).save(f'{out}_{L}_{fm}_t{t:.2f}.png')
                continue
            p = f'{out}_{L}_{fm}.mp4'; print('rendering', p, flush=True); render(card, p)
