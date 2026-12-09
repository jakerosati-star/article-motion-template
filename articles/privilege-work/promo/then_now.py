"""Then and now: a promo for JVL's members' note "It is a privilege to do this work." 10s loop, four sizes.
  0–2.6s  THE EARLY DAYS / 2018: the 2018 photo (five people in a borrowed conference room), slow push-in, with
          JVL's line "What started with five people in someone else's conference room…" (on screen from frame 0)
  2.6s    a Bulwark-red band wipes the photo to the 2026 all-hands; the year rolls 2018 -> 2026; "…is now this."
  6.2s    the close slaps in: "It is a privilege to do this work." — JONATHAN V. LAST, then the offer
          (UNLOCK YOUR BULWARK+ 30-DAY FREE TRIAL, the note's own wording)
  9.2s    everything crossfades back to the 2018 opening, so the loop is seamless
Brand black background, red rule under the photo, Special Gothic (Condensed for display, Semi Expanded for labels).
Usage: python3 then_now.py [--formats 4x5,1x1,9x16,16x9] [--still t,...]"""
import os, sys, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '../../..'))
sys.path.insert(0, ROOT)
from render_card import font, text_img, text_len

P = 10.0; FPS = 30; N = int(P * FPS)
RED = (228, 0, 43); WHITE = (255, 255, 255); GREY = (200, 200, 200)
A = np.array(Image.open(os.path.join(HERE, '../art_build/team_2018.jpg')).convert('RGB')).astype(np.float32)
B = np.array(Image.open(os.path.join(HERE, '../art_build/team_2026.jpg')).convert('RGB')).astype(np.float32)
BG = Image.open(os.path.join(ROOT, 'BACKGROUNDS', 'BULWARK-BACKGROUND-BLACK.jpg')).convert('RGB')
LOGO = Image.open(os.path.join(ROOT, 'BW Logos (transparent)', 'Horizontal Logo, White TRANSPARENT.png')).convert('RGBA')
LOGO = LOGO.crop(LOGO.getbbox())

# photo box (x, y, w, h); text box (x, y, w, h); logo (height, right edge x, bottom y); type sizes
FMT = {
    '4x5':  dict(size=(1080, 1350), photo=(0, 0, 1080, 640),  text=(70, 700, 940, 470),  logo=(54, 1010, 1170), s=(30, 150, 50, 92, 30, 34)),
    '1x1':  dict(size=(1080, 1080), photo=(0, 0, 1080, 560),  text=(64, 605, 952, 405),  logo=(48, 1016, 1020), s=(26, 124, 44, 80, 26, 30)),
    '9x16': dict(size=(1080, 1920), photo=(0, 250, 1080, 700), text=(64, 1000, 866, 470), logo=(52, 930, 1480), s=(30, 150, 50, 92, 30, 34)),
    '16x9': dict(size=(1920, 1080), photo=(0, 0, 1920, 720),  text=(90, 760, 1740, 280), logo=(52, 1830, 1030), s=(26, 112, 44, 84, 26, 30), wide=True),
}
TXT = dict(a=('THE EARLY DAYS', '2018', 'What started with five people in someone else’s conference room…'),
           b=('THE CURRENT TEAM', '2026', '…is now this.'),
           head='It is a privilege to do this work.', by='— JONATHAN V. LAST',
           cta='UNLOCK YOUR BULWARK+ 30-DAY FREE TRIAL')

def ease(u): u = min(1.0, max(0.0, u)); return u * u * (3 - 2 * u)
def eout(u): u = min(1.0, max(0.0, u)); return 1 - (1 - u) ** 3
def eob(u, s=1.7): u = min(1.0, max(0.0, u)) - 1; return 1 + (s + 1) * u ** 3 + s * u ** 2

def view(img, cx, cy, s, w, h):
    ih, iw = img.shape[:2]; ch = ih / s; cw = ch * w / h
    if cw > iw: cw = iw; ch = cw * h / w
    x0 = min(max(cx - cw / 2, 0), iw - cw); y0 = min(max(cy - ch / 2, 0), ih - ch)
    M = np.float32([[w / cw, 0, -x0 * w / cw], [0, h / ch, -y0 * h / ch]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_AREA if w / cw < 1 else cv2.INTER_CUBIC)

def wrap(txt, f, width):
    lines, cur = [], ''
    for w in txt.split(' '):
        t = (cur + ' ' + w).strip()
        if cur and text_len(t, f) > width: lines.append(cur); cur = w
        else: cur = t
    return lines + [cur]

def block(lines, f, col, lh):
    ims = [text_img(l, f, col) for l in lines]
    wdt = max(i.width for i in ims); im = Image.new('RGBA', (wdt, lh * (len(lines) - 1) + ims[-1].height), (0, 0, 0, 0))
    for k, i in enumerate(ims): im.alpha_composite(i, (0, k * lh))
    return im

def tag_img(txt, size):
    t = text_img(txt, font(700, 112.5, size), WHITE); bb = t.getchannel('A').getbbox()
    px, py = round(size * 0.5), round(size * 0.34)
    box = Image.new('RGBA', (bb[2] - bb[0] + 2 * px, bb[3] - bb[1] + 2 * py), RED + (255,))
    box.alpha_composite(t, (px - bb[0], py - bb[1])); return box

class Promo:
    def __init__(self, fmt):
        F = self.F = FMT[fmt]; self.W, self.H = F['size']
        s = max(self.W / BG.width, self.H / BG.height)
        bg = BG.resize((round(BG.width * s), round(BG.height * s)), Image.LANCZOS)
        self.bg = bg.crop(((bg.width - self.W) // 2, (bg.height - self.H) // 2, (bg.width - self.W) // 2 + self.W, (bg.height - self.H) // 2 + self.H)).convert('RGBA')
        st, sy, sc, sh, sb, scta = F['s']; tx, ty, tw, th = F['text']
        wide = F.get('wide')
        self.states = {}
        for k in ('a', 'b'):
            tag, year, cap = TXT[k]
            T = tag_img(tag, st); Y = text_img(year, font(700, 75, sy), WHITE)
            yb = Y.getchannel('A').getbbox()
            capw = (tw - (yb[2] + round(sy * 0.3))) if wide else tw
            fc = font(700, 75, sc); C = block(wrap(cap, fc, capw), fc, GREY, round(sc * 1.12))
            self.states[k] = (T, Y, yb, C)
        words = TXT['head'].split(' '); best = None
        for k in range(1, len(words)):                              # the most even two-line break
            l1, l2 = ' '.join(words[:k]), ' '.join(words[k:])
            wmax = max(text_len(l1, font(700, 75, 100)), text_len(l2, font(700, 75, 100)))
            if best is None or wmax < best[0]: best = (wmax, [l1, l2])
        size = min(round(sh * 1.25), int(100 * tw * (0.62 if wide else 1.0) / best[0]))
        fh = font(700, 75, size); hl = best[1]
        self.head = block(hl, fh, WHITE, round(fh.size * 1.02)); self.hsz = fh.size
        self.by = text_img(TXT['by'], font(700, 112.5, sb), GREY)
        ct = text_img(TXT['cta'], font(800, 75, round(scta * 1.15)), WHITE); cb = ct.getchannel('A').getbbox()   # condensed, so it clears the logo
        px, py = round(scta * 0.8), round(scta * 0.55)
        cta = Image.new('RGBA', (cb[2] - cb[0] + 2 * px, cb[3] - cb[1] + 2 * py), (0, 0, 0, 0))
        ImageDraw.Draw(cta).rounded_rectangle([0, 0, cta.width - 1, cta.height - 1], radius=cta.height // 2, fill=RED + (255,))
        cta.alpha_composite(ct, (px - cb[0], py - cb[1])); self.cta = cta
        lh, rx, by_ = F['logo']; lg = LOGO.resize((round(LOGO.width * lh / LOGO.height), lh), Image.LANCZOS)
        self.logo = (lg, (rx - lg.width, by_ - lg.height))

    def photo(self, t):
        x, y, w, h = self.F['photo']
        def pa(s): return view(A, 1440, 640, s, w, h)
        def pb(tt): u = ease((tt - 2.6) / 6.6); return view(B, 2350 + 1100 * u, 760, 1.55 - 0.12 * u, w, h)
        if t < 2.6: return pa(1.0 + 0.05 * ease(t / 2.6))
        if t < 3.2:
            u = ease((t - 2.6) / 0.6); xx = int(-60 + (w + 120) * u)
            f = pa(1.05).copy(); bb = pb(t); f[:, :max(0, xx)] = bb[:, :max(0, xx)]
            f[:, max(0, xx - 36):max(0, min(w, xx))] = RED; return f
        if t < 9.2: return pb(t)
        u = ease((t - 9.2) / 0.7); return pb(t) * (1 - u) + pa(1.0) * u

    def put(self, c, im, xy, a=1.0, sc=1.0):
        if a <= 0: return
        if abs(sc - 1) > 1e-3:
            w, h = im.size; im2 = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)
            xy = (round(xy[0] + w / 2 - im2.width / 2), round(xy[1] + h / 2 - im2.height / 2)); im = im2
        if a < 1: im = im.copy(); im.putalpha(im.getchannel('A').point(lambda v: int(v * a)))
        c.alpha_composite(im, (int(xy[0]), int(xy[1])))

    def state_layers(self, c, k, a, dy=0, year_clip=None):
        tx, ty, tw, th = self.F['text']; T, Y, yb, C = self.states[k]; wide = self.F.get('wide')
        self.put(c, T, (tx, ty + dy), a)
        yy = ty + T.height + round(T.height * 0.35) - yb[1]
        if year_clip is not None:                                   # rolling year: clipped to its line
            off = year_clip; lay = Image.new('RGBA', c.size, (0, 0, 0, 0)); lay.alpha_composite(Y, (tx, int(yy + off)))
            m = Image.new('L', c.size, 0); ImageDraw.Draw(m).rectangle([0, yy + yb[1] - 4, c.size[0], yy + yb[3] + 6], fill=255)
            lay.putalpha(Image.fromarray(np.minimum(np.asarray(lay.getchannel('A')), np.asarray(m))))
            self.put(c, lay, (0, 0), a)
        else:
            self.put(c, Y, (tx, yy + dy), a)
        if wide: cx, cy = tx + yb[2] + round(Y.height * 0.25), yy + yb[3] - C.height + round(C.height * 0.0) + dy
        else: cx, cy = tx, yy + yb[3] + round(T.height * 0.55) + dy
        self.put(c, C, (cx, cy), a)

    def frame(self, t):
        c = self.bg.copy(); x, y, w, h = self.F['photo']
        ph = Image.fromarray(np.clip(self.photo(t), 0, 255).astype(np.uint8)).convert('RGBA')
        c.alpha_composite(ph, (x, y))
        ImageDraw.Draw(c).rectangle([x, y + h - 4, x + w, y + h + 4], fill=RED)       # red rule under the photo
        tx, ty, tw, th = self.F['text']
        # text states
        if t < 2.6 or t >= 9.2:
            a = 1.0 if t < 2.6 else ease((t - 9.2) / 0.7)
            self.state_layers(c, 'a', a)
        elif t < 3.2:
            u = ease((t - 2.65) / 0.45); yh = self.states['a'][1].height
            T, Y, yb, C = self.states['a']
            # tag + caption crossfade with a small rise; the year rolls up
            uo, ui = ease(u / 0.5), ease((u - 0.5) / 0.5)            # tags swap one after the other
            self.put(c, self.states['a'][0], (tx, ty - 8 * uo), 1 - uo)
            self.put(c, self.states['b'][0], (tx, ty + 8 * (1 - ui)), ui)
            self.state_layers_partial(c, u)
        elif t < 6.2:
            self.state_layers(c, 'b', 1.0)
        else:
            u = ease((t - 6.2) / 0.3)
            if u < 1: self.state_layers(c, 'b', 1 - u, dy=-14 * u)
            out = 1 - ease((t - 9.2) / 0.6)
            hs = eob((t - 6.3) / 0.35); ha = min(1.0, max(0.0, (t - 6.3) / 0.1))
            hx, hy = tx, ty
            self.put(c, self.head, (hx, hy), ha * out, 0.86 + 0.14 * hs if t < 6.65 else 1.0)
            byy = hy + self.head.height + round(self.hsz * 0.28)
            ba = ease((t - 6.65) / 0.3)
            self.put(c, self.by, (hx, byy + 10 * (1 - ba)), ba * out)
            cy_ = byy + self.by.height + round(self.hsz * 0.42)
            if self.F.get('wide'):
                cx_ = tx + tw - self.cta.width - 160; cy_ = hy + (self.head.height - self.cta.height) // 2
            else: cx_ = hx
            cs = eob((t - 6.9) / 0.35); ca = min(1.0, max(0.0, (t - 6.9) / 0.1))
            self.put(c, self.cta, (cx_, cy_), ca * out, 0.8 + 0.2 * cs if t < 7.25 else 1.0)
        lg, lxy = self.logo; c.alpha_composite(lg, lxy)
        return c.convert('RGB')

    def state_layers_partial(self, c, u):
        """during the cut: the old year and caption rise and fade out, then the new ones rise in"""
        tx, ty, tw, th = self.F['text']; wide = self.F.get('wide')
        uo = ease(u / 0.5); ui = ease((u - 0.5) / 0.5)
        for k, al, dy in (('a', 1 - uo, -28 * uo), ('b', ui, 28 * (1 - ui))):
            T, Y, yb, C = self.states[k]
            yy = ty + T.height + round(T.height * 0.35) - yb[1]
            self.put(c, Y, (tx, yy + dy), al)
            if wide: cx, cy = tx + yb[2] + round(Y.height * 0.25), yy + yb[3] - C.height + dy
            else: cx, cy = tx, yy + yb[3] + round(T.height * 0.55) + dy
            self.put(c, C, (cx, cy), al)

def render(p, path):
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{p.W}x{p.H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'slow', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    for i in range(N): enc.stdin.write(np.asarray(p.frame(i / FPS)).tobytes())
    enc.stdin.close(); enc.wait()

if __name__ == '__main__':
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1].split(',') if k in sys.argv else d
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    for fm in arg('--formats', list(FMT)):
        p = Promo(fm)
        if '--still' in sys.argv:
            for t in map(float, arg('--still', [])): p.frame(t).save(os.path.join(HERE, 'out', f'then-now_{fm}_t{t:.2f}.png'))
            continue
        out = os.path.join(HERE, 'out', f'then-now_{fm}.mp4'); print('rendering', out, flush=True); render(p, out)
        p.frame(8.0).save(os.path.join(HERE, 'out', f'then-now_{fm}_end.png'))
