"""Collage-style pull-quote explorations, borrowing from the Bulwark podcast art: the host as a cut-out 'sticker'
with a thick white border and a soft shadow, copy on torn white paper strips, gritty poster-wall textures, the white
ship icon in the corner. Static 4:5 frames for review.
Usage: python3 collage.py <card.json>   -> <out>_C1.png, _C2.png, _C3.png next to the json"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import quote_card as Q
from quote_card import font, text_img, text_len, tokens, wrap, fit, RED, WHITE, BLACK

W, H = 1080, 1350
PAPER = (246, 243, 236); INK = (16, 16, 16); YELLOW = (0xFF, 0xBA, 0x2E)   # emphasis colour
rng = np.random.default_rng(7)

def texture(w, h, dark=1.0, kind='bg-darkred'):
    t = Q.backdrop_fill(kind, w, h)
    if dark < 1: t = Image.fromarray((np.asarray(t).astype(np.float32) * dark).astype(np.uint8))
    return t.convert('RGBA')

def red_texture(w, h):
    """the bright Bulwark red with the poster wall showing through faintly (so black and white type both read)"""
    t = np.asarray(Q.backdrop_fill('poster', w, h).convert('L')).astype(np.float32)
    n = (t - t.mean()) / (t.std() + 1e-6)
    a = np.float32(RED)[None, None, :] * np.clip(1 + 0.09 * n, 0.7, 1.15)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert('RGBA')

def torn_mask(w, h, rough=5, step=6, seed=0):
    """a rectangle whose edges are torn: jittered points every few px, plus a little low-frequency wobble"""
    r = np.random.default_rng(seed); S = 4; pts = []
    def jit(n): return r.normal(0, rough * 0.5, n) + np.convolve(r.normal(0, rough, n + 8), np.ones(9) / 9, 'valid')
    xs = np.arange(0, w + 1, step); ys = np.arange(0, h + 1, step)
    top = [(x, j) for x, j in zip(xs, jit(len(xs)))]; bot = [(x, h + j) for x, j in zip(xs[::-1], jit(len(xs)))]
    rgt = [(w + j, y) for y, j in zip(ys, jit(len(ys)))]; lft = [(j, y) for y, j in zip(ys[::-1], jit(len(ys)))]
    pts = top + rgt + bot + lft
    pad = rough * 3
    m = Image.new('L', ((w + 2 * pad) * S, (h + 2 * pad) * S), 0)
    ImageDraw.Draw(m).polygon([((x + pad) * S, (y + pad) * S) for x, y in pts], fill=255)
    return m.resize((w + 2 * pad, h + 2 * pad), Image.LANCZOS), pad

def paper(w, h, col=PAPER, rough=5, seed=0, grain=True):
    m, pad = torn_mask(w, h, rough, seed=seed)
    a = np.zeros((m.height, m.width, 3), np.float32) + np.float32(col)
    if grain: a += np.random.default_rng(seed).normal(0, 3, (m.height, m.width, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert('RGBA'); im.putalpha(m)
    return im, pad

def shadow(im, blur=10, off=(6, 10), alpha=0.45):
    a = im.getchannel('A').filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * alpha))
    s = Image.new('RGBA', im.size, (0, 0, 0, 0)); s.putalpha(a)
    out = Image.new('RGBA', (im.width + abs(off[0]) + 2 * blur, im.height + abs(off[1]) + 2 * blur), (0, 0, 0, 0))
    out.alpha_composite(s, (blur + off[0], blur + off[1])); out.alpha_composite(im, (blur, blur))
    return out, blur

def strip(txt, size, fg=INK, bg=PAPER, rot=0.0, seed=0, wt=800, wd=75, padx=None):
    """a line of type on a torn paper strip, slightly rotated, with a shadow"""
    f = font(wt, wd, size); t = text_img(txt, f, fg)
    padx = padx or round(size * 0.35)
    bb = t.getchannel('A').getbbox()                       # the ink, so the type sits optically centred on the strip
    ink = bb[3] - bb[1]; h = round(ink + size * 0.62)
    p, pad = paper(t.width + 2 * padx, h, bg, rough=max(3, size // 14), seed=seed)
    p.alpha_composite(t, (pad + padx, pad + (h - ink) // 2 - bb[1]))
    p = p.rotate(rot, resample=Image.BICUBIC, expand=True)
    return shadow(p, blur=6, off=(3, 6), alpha=0.5)

def sticker(cut, border=24, seed=0, facet=None):
    """cut-out with a solid off-white border cut in straight segments, like it was trimmed with scissors (the
    podcast-art treatment): dilate the silhouette, then simplify its outline to a polygon. The simplification
    tolerance (facet) stays well under the border width, so the polygon never cuts into the person."""
    facet = facet or border * 0.55
    a = np.asarray(cut.getchannel('A')).astype(np.float32) / 255
    pad = border * 3; A = np.pad(a, pad)
    core = (A > 0.35).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border + 1, 2 * border + 1))
    grown = cv2.dilate(core, k)
    cs, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    S = 4; m = Image.new('L', (A.shape[1] * S, A.shape[0] * S), 0); d = ImageDraw.Draw(m)
    for cnt in cs:
        poly = cv2.approxPolyDP(cnt, facet, True)[:, 0, :]
        d.polygon([(float(x) * S, float(y) * S) for x, y in poly], fill=255)
    m = m.resize((A.shape[1], A.shape[0]), Image.LANCZOS)
    g = np.random.default_rng(seed).normal(0, 2.5, (A.shape[0], A.shape[1], 1))
    paper_ = Image.fromarray(np.clip(np.float32((236, 236, 230)) + g, 0, 255).astype(np.uint8)).convert('RGBA')
    paper_.putalpha(m)
    out = Image.new('RGBA', paper_.size, (0, 0, 0, 0)); out.alpha_composite(paper_); out.alpha_composite(cut, (pad, pad))
    return shadow(out, blur=10, off=(6, 10), alpha=0.4)

def lines_with_patches(c, ls, f, x, y, lh, hi, col, hicol, seed=0):
    """draw the quote; each run of emphasised words sits on a torn white paper patch, with extra space opened up on
    either side of the run so the patch never covers the neighbouring words"""
    sp = text_len(' ', f); gap = round(f.size * 0.26); padx = round(f.size * 0.16); pady = round(f.size * 0.15)
    r = np.random.default_rng(seed)
    for li, ln in enumerate(ls):
        pos, cx, prev = [], x, False
        for k, (i, w) in enumerate(ln):
            h_ = i in hi
            if k and h_ != prev: cx += gap                      # open up space at the edges of the run
            if k == 0 and h_: cx += padx                        # a run starting the line: keep the patch inside the margin
            pos.append((cx, i, w, h_)); cx += text_len(w, f) + sp; prev = h_
        runs = [p for p in pos if p[3]]
        if runs:
            x0 = runs[0][0]; x1 = runs[-1][0] + text_len(runs[-1][2], f)
            txt = ' '.join(p[2] for p in runs); bb = text_img(txt, f, BLACK).getchannel('A').getbbox()
            p, _ = paper(round(x1 - x0) + 2 * padx, (bb[3] - bb[1]) + 2 * pady, PAPER, rough=max(3, f.size // 16), seed=seed + li)
            p = p.rotate(float(r.uniform(-1.5, 1.5)), resample=Image.BICUBIC, expand=True)
            p, _ = shadow(p, blur=6, off=(3, 6), alpha=0.45)
            cxp = (x0 + x1) / 2; cyp = y + li * lh + (bb[1] + bb[3]) / 2
            c.role = ('patch', li); c.alpha_composite(p, (round(cxp - p.width / 2), round(cyp - p.height / 2)))
        for cx, i, w, h_ in pos:
            xy = (round(cx), round(y + li * lh))
            if h_:          # the emphasised words: plain first, turning black once the paper lands behind them
                c.role = ('hiplain', li); c.alpha_composite(text_img(w, f, col), xy)
                c.role = ('hi', li); c.alpha_composite(text_img(w, f, hicol), xy)
            else:
                c.role = ('line', li); c.alpha_composite(text_img(w, f, col), xy)

def ship(h, name='Horizontal Logo, White TRANSPARENT.png'): return Q.logo(name, h)   # full wordmark: ship + THE BULWARK

def quote_lines(cfg, width, max_h, start, wt=700, lhk=1.06):
    """fit the quote; then avoid a lone word on the last line by easing the size down a little (up to 12%)"""
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    words = words[:-1] + [words[-1] + '\u201d']          # closing quote mark hangs on the last word
    f, ls = fit(words, wt, 75, width, max_h, start, lhk)
    s0 = f.size
    while len(ls) > 1 and len(ls[-1]) == 1 and f.size > s0 * 0.88:
        f = font(wt, 75, f.size - 1); ls = wrap(words, f, width)
    return words, hi, f, ls, round(f.size * lhk)

def load_cut(cfg, scale, extend=0):
    """the person cut-out; extend > 0 continues the bottom (the photo's cropped torso) downward by that many px of
    the final size, repeating its last rows, so a sticker placed high still runs off the bottom of the frame"""
    c = Image.open(os.path.join(HERE, 'cutouts', cfg['headshot'] + '.png')).convert('RGBA')
    c = c.crop(c.getbbox())
    if extend:
        e = round(extend / scale); a = np.asarray(c)
        c = Image.fromarray(np.concatenate([a, np.repeat(a[-3:-2], e, 0)], 0))
    return c.resize((round(c.width * scale), round(c.height * scale)), Image.LANCZOS)

# ---- C1: sticker portrait on the poster wall ---------------------------------------------------------------------
def scene(kind, size):
    """a Scene (quote_card.py) so the same drawing makes the still and the animation; the background is its own layer"""
    c = Q.Scene(size, (0, 0, 0)); c.meta = dict(side=False, style='collage')
    c.role = 'bg'; c.alpha_composite(texture(*size, kind=kind)); return c

# per-format geometry. st = sticker scale, off = how far it overhangs the right / bottom edges. Quote: qx, qtop, qw, qh,
# qs = starting type size; qm = (quote-mark size, x, y); name = (x, y, type size); logo = (x, bottom, height).
# 9:16 keeps the quote, name, logo and her face out of the platform overlays (top 250, bottom 420, right 140).
C1_FMT = {
    '4x5':  dict(size=(1080, 1350), st=0.62, off=(70, 150),  qx=75, qtop=240, qw=900, qh=470, qs=84, qm=(280, 56, 20),  name=(60, 1050, 46), logo=(75, 1275, 70)),
    '1x1':  dict(size=(1080, 1080), st=0.50, off=(60, 110),  qx=70, qtop=190, qw=900, qh=380, qs=78, qm=(220, 50, 10),  name=('after', 40, 40),  logo=(64, 1016, 58)),
    '9x16': dict(size=(1080, 1920), st=0.84, off=(100, 0), top=960, extend=300, qx=64, qtop=420, qw=866, qh=540, qs=90, qm=(240, 56, 250), name=(56, 1290, 44), logo=(64, 1480, 72)),
    '16x9': dict(size=(1920, 1080), st=0.95, off=(120, 150), qx=90, qtop=230, qw=900, qh=520, qs=80, qm=(240, 70, 10),  name=(80, 820, 42),  logo=(90, 1010, 66)),
}
C2_FMT = {
    '4x5':  dict(size=(1080, 1350), st=0.58, off=(90, 150),  qx=70, qtop=250, qw=830, qh=560, qs=66, qm=(280, 56, 20),  name=(70, 1020, 44), logo=(75, 1275, 70)),
    '1x1':  dict(size=(1080, 1080), st=0.48, off=(70, 110),  qx=64, qtop=190, qw=840, qh=420, qs=60, qm=(220, 50, 10),  name=('after', 40, 40),  logo=(64, 1016, 58)),
    '9x16': dict(size=(1080, 1920), st=0.84, off=(100, 0), top=990, extend=300, qx=64, qtop=420, qw=800, qh=560, qs=72, qm=(240, 56, 250), name=(60, 1290, 42), logo=(64, 1480, 72)),
    '16x9': dict(size=(1920, 1080), st=0.92, off=(120, 150), qx=80, qtop=230, qw=860, qh=560, qs=62, qm=(240, 70, 10),  name=(80, 830, 42),  logo=(90, 1010, 66)),
}

def place_sticker(c, cfg, F, seed):
    CW, CH = F['size']; st, b = sticker(load_cut(cfg, F['st'], F.get('extend', 0)), border=26, seed=seed)
    y = F['top'] if 'top' in F else CH - st.height + F['off'][1]        # 'top' pins the sticker's top edge instead
    c.role = 'sticker'; c.alpha_composite(st, (CW - st.width + F['off'][0], y))

def name_logo(c, cfg, F, fg, bg, rot, seed, qend=None):
    """name strip + wordmark. name=('after', gap, size) puts the strip right under the quote (qend = its bottom)"""
    x, y, sz = F['name']
    if x == 'after': x, y = F['qx'] - 14, qend + y
    n, _ = strip(cfg['author'], sz, fg=fg, bg=bg, rot=rot, seed=seed); c.role = 'name'; c.alpha_composite(n, (x, y))
    lx, lb, lh = F['logo']; lg = ship(lh); c.role = 'logo'; c.alpha_composite(lg, (lx, lb - lg.height))

def C1(cfg, fmt='4x5'):
    F = C1_FMT[fmt]; c = scene('bg-red', F['size'])     # brand red background
    place_sticker(c, cfg, F, 1)
    words, hi, f, ls, lh = quote_lines(cfg, F['qw'], F['qh'], F['qs'], lhk=1.22)
    m, mx, my = F['qm']; c.role = 'qmark'; c.alpha_composite(Q.qmark(m, BLACK), (mx, my))
    lines_with_patches(c, ls, f, F['qx'], F['qtop'], lh, hi, WHITE, BLACK, seed=11)
    name_logo(c, cfg, F, INK, PAPER, 2, 3, qend=F['qtop'] + len(ls) * lh)
    return c

# ---- C2: the quote torn out line by line ----------------------------------------------------------------------------
def C2(cfg, fmt='4x5'):
    F = C2_FMT[fmt]; c = scene('bg-black', F['size'])   # brand black background
    place_sticker(c, cfg, F, 2)
    words, hi, f, ls, lh = quote_lines(cfg, F['qw'], F['qh'], F['qs'], wt=800, lhk=1.5)
    m, mx, my = F['qm']; c.role = 'qmark'; c.alpha_composite(Q.qmark(m, PAPER), (mx, my))
    y = F['qtop']; r = np.random.default_rng(5)
    for li, ln in enumerate(ls):
        # a strip per line; highlighted words go on their own yellow strip, tucked into the line
        segs, cur, curhi = [], [], None
        for i, w in ln:
            h_ = i in hi
            if curhi is None or h_ == curhi: cur.append(w)
            else: segs.append((' '.join(cur), curhi)); cur = [w]
            curhi = h_
        segs.append((' '.join(cur), curhi))
        x = F['qx'] + int(r.integers(-6, 14))
        for txt, h_ in segs:
            s_, pad = strip(txt, f.size, fg=INK, bg=YELLOW if h_ else PAPER, rot=float(r.uniform(-1.6, 1.6)), seed=li * 7 + len(txt), wd=75)
            c.role = ('line', li); c.alpha_composite(s_, (x - 10, y - 8))
            x += s_.width - 26
        y += lh
    name_logo(c, cfg, F, WHITE, RED, -2, 9, qend=y)
    return c

FORMATS = ['4x5', '1x1', '9x16', '16x9']

# ---- C3: the A2 split, but the photo breaks out over a torn edge ------------------------------------------------------
def C3(cfg):
    c = texture(W, H)                       # the dark poster wall up top; the tear reveals the bright red panel
    SP = 600
    # red quote panel with a torn top edge
    p, pad = paper(W + 80, H - SP + 60, RED, rough=9, seed=4, grain=False)
    red = texture(p.width, p.height, kind='bg-red'); red.putalpha(p.getchannel('A')); p = red      # brand red, torn
    sh, b = shadow(p, blur=12, off=(0, -8), alpha=0.5)
    st, sb = sticker(load_cut(cfg, 0.58), border=24, seed=5)
    c.alpha_composite(st, ((W - st.width) // 2 + 40, SP - st.height + 300))     # her shoulders tuck under the tear
    c.alpha_composite(sh, (-40 - pad - b, SP - pad - b))
    n, _ = strip(cfg['author'], 40, rot=-3, seed=6); c.alpha_composite(n, (50, SP - 40))
    lg = ship(84); c.alpha_composite(lg, (W - 75 - lg.width, H - 70 - lg.height))
    c.alpha_composite(Q.qmark(150, BLACK), (66, SP + 60))
    words, hi, f, ls, lh = quote_lines(cfg, W - 150, H - 90 - (SP + 190) - 70, 84)
    Q.draw_lines(c, ls, f, 75, SP + 190, lh, WHITE, hi, BLACK)
    return c

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    out = os.path.join(base, cfg.get('out', 'card'))
    fmts = sys.argv[sys.argv.index('--formats') + 1].split(',') if '--formats' in sys.argv else FORMATS
    for fn in (C1, C2):
        for fm in fmts:
            fn(cfg, fm).flatten().convert('RGB').save(f'{out}_{fn.__name__}_{fm}.png'); print('wrote', f'{out}_{fn.__name__}_{fm}.png')
