"""Animated collage quote cards (C1, C2): a 10s loop. Frame 0 already shows the author sticker, the quote mark and the
first line of the quote (with its emphasis); everything else builds on from 0.1s and then holds to the end (no fade-out). Everything is 'slapped on' like paper: each piece drops in
slightly large and twisted, lands with a small overshoot, and casts its shadow as it lands.
  0.10-0.55  the author sticker slaps on (bottom-right), then sways gently for the rest of the loop
  0.30       the quote mark (C1)
  0.45-      the quote, line by line ~0.16s apart (C1: lines rise in; C2: each torn strip slaps on)
  in step    C1: as each line with the key phrase arrives, its torn paper patch slaps on and the words turn red
  after      the name strip slaps on (the logo is on screen, still, from frame 0)
  to 10.0    the finished card holds; nothing fades out, so the text stays readable to the last frame
Usage: python3 collage_anim.py <card.json> [--layouts C1,C2] [--formats 4x5,1x1,9x16,16x9]"""
import os, sys, json, math, subprocess
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import collage, anim
from anim import clamp, eoc, ramp, merge_roles, with_alpha

P = 10.0; FPS = 30; N = int(P * FPS); TAU = 2 * math.pi

def slap(c, im, xy, t, t0, d=0.32, twist=4.0, big=0.16, out=1.0):
    """drop in from slightly larger and twisted, land with a small overshoot"""
    u = ramp(t, t0, d)
    if u <= 0: return
    e = anim.eob(u, 1.6)
    s = 1 + big * (1 - e); rot = twist * (1 - e)
    if abs(s - 1) > 1e-3 or abs(rot) > 0.05:
        w, h = im.size
        r = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        if abs(rot) > 0.05: r = r.rotate(rot, resample=Image.BICUBIC, expand=True)
        xy = (round(xy[0] + w / 2 - r.width / 2), round(xy[1] + h / 2 - r.height / 2)); im = r
    c.alpha_composite(with_alpha(im, min(1, u * 4) * out), xy)

class CollageCard:
    def __init__(self, scene, kind):
        self.sway = 1.2; self.kind = kind; self.R = merge_roles(scene); self.W, self.H = scene.size
        self.lines = sorted({r[1] for r in self.R if isinstance(r, tuple)})
        # promo cards (no author) build a little slower, then the copy floats gently; quote cards keep their pace
        self.promo = kind in collage.PROMO_LAYOUTS
        self.k = 1.6 if self.promo else 1.3                    # time stretch for the build (quote cards: a tad slower than first made)
        self.t_line = lambda n: -1.0 if n == 0 else self.k * (0.10 + 0.16 * (n - 1))    # line 0 is on screen from frame 0
        last = self.t_line(max(self.lines)) if self.lines else 0.5
        self.patch_lines = sorted(r[1] for r in self.R if isinstance(r, tuple) and r[0] == 'patch')
        self.t_pat = lambda n: self.t_line(n) + 0.14 * self.k   # each patch lands right as its own line arrives
        self.settle = last + 0.6 * self.k                       # the build is done; the light motion eases in
        self.t_name = last + 0.35 * self.k
        self.t_logo = self.t_name + 0.2
        rr = np.random.default_rng(3); self.twist = {n: float(rr.uniform(-6, 6)) for n in self.lines}

    def float_(self, t):
        """promo cards: once built, the copy drifts up and down a few px (2 slow cycles a loop); 0 at frame 0"""
        if not self.promo: return 0.0
        return -5.0 * math.sin(TAU * t / (P / 2)) * eoc(ramp(t, self.settle, 1.2))

    def frame(self, t):
        R = self.R; c = Image.new('RGBA', (self.W, self.H), (0, 0, 0, 255))
        out = 1.0                                                  # no fade-out: the text holds to the last frame
        c.alpha_composite(*R['bg'])
        if 'sticker' in R:                                          # on screen from frame 0, swaying gently (2 cycles a loop)
            im, xy = R['sticker']
            u = 1.0
            if u > 0:
                sway = self.sway * math.sin(TAU * t / (P / 2))
                e = 1.0; s = 1.0; rot = sway
                w, h = im.size
                r = im.resize((round(w * s), round(h * s)), Image.BICUBIC).rotate(rot, resample=Image.BICUBIC, expand=True)
                c.alpha_composite(r, (round(xy[0] + w / 2 - r.width / 2), round(xy[1] + h / 2 - r.height / 2)))
        if 'qmark' in R: c.alpha_composite(*R['qmark'])            # on screen from frame 0
        if 'nltag' in R: c.alpha_composite(*R['nltag'])            # the newsletter title tag too
        for n in self.lines:
            t0 = self.t_line(n); o_ = 1.0 if n == 0 else out
            if self.kind == 'C2':                                   # each torn strip slaps on
                slap(c, *R[('line', n)], t, t0, d=0.30 * self.k, twist=self.twist[n], big=0.12, out=o_)
                continue
            u = eoc(ramp(t, t0, 0.42 * self.k))                     # C1: lines rise in
            if u <= 0: continue
            dy = round(26 * (1 - u) + self.float_(t)); al = u * o_
            if ('patch', n) in R:
                k = self.patch_lines.index(n); im, xy = R[('patch', n)]
                slap(c, im, (xy[0], xy[1] + round(self.float_(t))), t, self.t_pat(n), d=0.28 * self.k, twist=5 * (-1) ** k, big=0.2, out=o_)
            for kind in ('line',):
                if (kind, n) in R:
                    im, xy = R[(kind, n)]; c.alpha_composite(with_alpha(im, al), (xy[0], xy[1] + dy))
            if ('hi', n) in R:                                      # white until its paper lands, then black
                sw = ramp(t, self.t_pat(n) + 0.12 * self.k, 0.12 * self.k)
                im, xy = R[('hiplain', n)]; c.alpha_composite(with_alpha(im, al * (1 - sw)), (xy[0], xy[1] + dy))
                im, xy = R[('hi', n)]; c.alpha_composite(with_alpha(im, al * sw), (xy[0], xy[1] + dy))
        if 'name' in R: slap(c, *R['name'], t, self.t_name, d=0.30 * self.k, twist=-6, big=0.18, out=out)
        if 'logo' in R: c.alpha_composite(*R['logo'])              # on screen from frame 0, still: the eye stays on the quote
        return c.convert('RGB')

def render(card, path):
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{card.W}x{card.H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', '-preset', 'slow', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.asarray(card.frame(i / FPS)).tobytes())
    enc.stdin.close(); enc.wait()

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    if 'newsletter' not in cfg and cfg.get('source'):
        import newsletter
        try:
            cfg['newsletter'] = newsletter.newsletter_for(cfg['source']); json.dump(cfg, open(path, 'w'), indent=2, ensure_ascii=False)
        except Exception as e: print('could not look up the newsletter (%s)' % e)
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1].split(',') if k in sys.argv else d
    out = os.path.join(base, cfg.get('out', 'card'))
    for L in arg('--layouts', list(collage.PROMO_LAYOUTS) if 'headline' in cfg else ['C1', 'C2'] if cfg.get('headshot') else ['C1']):
        for fm in arg('--formats', collage.FORMATS):
            card = CollageCard(getattr(collage, L)(cfg, fm), L)
            p = f'{out}_{L}_{fm}.mp4'; print('rendering', p, flush=True); render(card, p)
