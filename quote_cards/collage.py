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

def text_halo(w, f, col, halo):
    """a word with a soft shadow behind it (halo = (rgb, strength) or None); returns (image, offset)"""
    t = text_img(w, f, col)
    if not halo: return t, (0, 0)
    pad = max(6, f.size // 6)
    big = Image.new('RGBA', (t.width + 2 * pad, t.height + 2 * pad), (0, 0, 0, 0))
    a = Image.new('L', big.size, 0); a.paste(t.getchannel('A'), (pad, pad))
    a = a.filter(ImageFilter.GaussianBlur(f.size / 14)).point(lambda v: int(min(255, v * halo[1])))
    sh = Image.new('RGBA', big.size, tuple(halo[0]) + (0,)); sh.putalpha(a)
    big.alpha_composite(sh, (0, max(1, f.size // 40))); big.alpha_composite(t, (pad, pad))
    return big, (-pad, -pad)

def lines_with_patches(c, ls, f, x, y, lh, hi, col, hicol, seed=0, halo=None):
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
            p, _ = paper(round(x1 - x0) + 2 * padx, (bb[3] - bb[1]) + 2 * pady, PAPER, rough=min(5, max(3, f.size // 16)), seed=seed + li)
            p = p.rotate(float(r.uniform(-1.5, 1.5)), resample=Image.BICUBIC, expand=True)
            p, _ = shadow(p, blur=6, off=(3, 6), alpha=0.45)
            cxp = (x0 + x1) / 2; cyp = y + li * lh + (bb[1] + bb[3]) / 2
            c.role = ('patch', li); c.alpha_composite(p, (round(cxp - p.width / 2), round(cyp - p.height / 2)))
        for cx, i, w, h_ in pos:
            xy = (round(cx), round(y + li * lh))
            if h_:          # the emphasised words: plain first, turning black once the paper lands behind them
                im_, o_ = text_halo(w, f, col, halo); c.role = ('hiplain', li); c.alpha_composite(im_, (xy[0] + o_[0], xy[1] + o_[1]))
                c.role = ('hi', li); c.alpha_composite(text_img(w, f, hicol), xy)
            else:
                im_, o_ = text_halo(w, f, col, halo); c.role = ('line', li); c.alpha_composite(im_, (xy[0] + o_[0], xy[1] + o_[1]))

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
    the final size, so a sticker placed high still runs off the bottom of the frame. The fill is the bottom rows'
    colour smoothed sideways (repeating a raw row smears every detail into vertical streaks), blended into the photo
    over a band, with fine grain so it matches the photo's texture"""
    c = Image.open(os.path.join(HERE, 'cutouts', cfg['headshot'] + '.png')).convert('RGBA')
    c = c.crop(c.getbbox())
    if extend:
        e = round(extend / scale); a = np.asarray(c).astype(np.float32)
        src = a[-12:-2].mean(0)                                              # colour of the last rows, averaged
        rgb = cv2.GaussianBlur(src[None, :, :3], (0, 0), sigmaX=max(8, a.shape[1] / 40))[0]
        sd = float(a[-12:-2][a[-12:-2, :, 3] > 128][:, :3].std()) * 0.6          # match the photo's grain
        g = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (e, a.shape[1])).astype(np.float32), (0, 0), 0.8)
        rgb = np.clip(rgb[None] + (g / g.std() * sd)[..., None], 0, 255)
        al = np.where(src[:, 3:] > 128, 255.0, 0.0)                         # crisp edge: a soft one smears into a haze
        al = cv2.GaussianBlur(al.T, (0, 0), sigmaX=1.0).T
        al = np.repeat(al[None], e, 0)
        ext = np.concatenate([rgb, al], 2)
        band = min(160, a.shape[0] // 4)                                     # fade the photo's last rows into the fill
        k = np.linspace(0, 1, band)[:, None, None]
        a[-band:, :, :3] = a[-band:, :, :3] * (1 - k) + ext[:band, :, :3] * k
        c = Image.fromarray(np.clip(np.concatenate([a, ext], 0), 0, 255).astype(np.uint8))
    return c.resize((round(c.width * scale), round(c.height * scale)), Image.LANCZOS)

# ---- C1: sticker portrait on the poster wall ---------------------------------------------------------------------
# newsletter -> (title tag, background). Backgrounds are the artboards of THE_BULWARK_NEWSLETTERS_BACKGROUNDS.ai,
# matched to the newsletter banners. A quote with no "newsletter" uses the brand red.
NL_DIR = os.path.join(HERE, 'textures', 'newsletters')
NEWSLETTERS = {
    'triad':            ("JVL'S TRIAD", 'bg-01.jpg'),
    'morning-shots':    ('MORNING SHOTS', 'bg-02.jpg'),
    'press-pass':       ('PRESS PASS', 'bg-03.jpg'),
    'false-flag':       ('FALSE FLAG', 'bg-04.jpg'),
    'the-opposition':   ('THE OPPOSITION', 'bg-05.jpg'),
    'receipts':         ('RECEIPTS', 'bg-06.jpg'),
    'hollywood':        ('THE BULWARK GOES TO HOLLYWOOD', 'bg-07.jpg'),
    'huddled-masses':   ('HUDDLED MASSES', 'bg-08.jpg'),
    'the-breakdown':    ('THE BREAKDOWN', 'bg-09.jpg'),
    'overtime':         ('OVERTIME', 'bg-10.jpg'),
    'focus-group':      ('THE FOCUS GROUP', 'bg-11-focus-group.jpg'),
}
for _k, (_t, _f) in NEWSLETTERS.items(): Q.TEXTURES['nl-' + _k] = os.path.join(NL_DIR, _f)

def hl_colour(cfg):
    """emphasis type on the torn paper: Bulwark red by default; a card can set "highlight_color" to "ink" or a hex"""
    v = cfg.get('highlight_color', 'red')
    if v == 'red': return RED
    if v in ('ink', 'black'): return BLACK
    v = v.lstrip('#'); return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))

def _lum(c):
    c = np.asarray(c, np.float64) / 255; c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
def _contrast(a, b): la, lb = max(a, b), min(a, b); return (la + 0.05) / (lb + 0.05)
def palette(kind, size):
    """readable colours for a background: quote text white or ink, whichever contrasts more with the background
    (judged on its brightest 20%, since the pattern icons are what the type crosses); quote mark and title tag to
    match. The emphasis is always ink on torn paper."""
    bg = np.asarray(Q.backdrop_fill(kind, *size).convert('RGB')).reshape(-1, 3)
    L = _lum(bg); lo, hi = np.percentile(L, 20), np.percentile(L, 80)
    white_c = _contrast(1.0, hi); ink_c = _contrast(float(_lum(np.array(INK))), lo)
    light = ink_c > white_c
    dark = float(np.median(L)) < 0.03
    mid = (not light) and float(np.median(L)) > 0.06                 # mid-tone: white type gets a soft shadow
    return dict(halo=((0, 0, 0), 1.6) if mid else None, text=INK if light else WHITE, qmark=(PAPER if dark else (INK if light else BLACK)),
                tag_bg=RED if dark else (INK if not light or True else INK), tag_fg=WHITE, light=light)

def scene(kind, size):
    """a Scene (quote_card.py) so the same drawing makes the still and the animation; the background is its own layer"""
    c = Q.Scene(size, (0, 0, 0)); c.meta = dict(side=False, style='collage')
    c.role = 'bg'; c.alpha_composite(texture(*size, kind=kind)); return c

# per-format geometry. st = sticker scale, off = how far it overhangs the right / bottom edges. Quote: qx, qtop, qw, qh,
# qs = starting type size; qm = (quote-mark size, x, y); name = (x, y, type size); logo = (x, bottom, height).
# 9:16 keeps the quote, name, logo and her face out of the platform overlays (top 250, bottom 420, right 140).
C1_FMT = {
    '4x5':  dict(size=(1080, 1350), st=0.62, off=(70, 150),  qx=75, qtop=240, qw=900, qh=520, qs=92, qm=(280, 56, 20),  name=(60, 1050, 46), logo=(75, 1275, 70)),
    '1x1':  dict(size=(1080, 1080), st=0.50, off=(60, 110),  qx=70, qtop=190, qw=900, qh=440, qs=88, qm=(220, 50, 10),  name=('after', 40, 40),  logo=(64, 1016, 58)),
    '9x16': dict(size=(1080, 1920), st=0.84, off=(100, 0), top=960, extend=300, qx=64, qtop=420, qw=866, qh=600, qs=98, qm=(240, 56, 250), name=(56, 1290, 44), logo=(64, 1480, 72)),
    '16x9': dict(size=(1920, 1080), st=0.74, off=(110, 150), qx=90, qtop=230, qw=1180, qh=560, qs=104, qm=(240, 70, 10),  name=(80, 820, 42),  logo=(90, 1010, 66)),
}
C2_FMT = {
    '4x5':  dict(size=(1080, 1350), st=0.58, off=(90, 150),  qx=70, qtop=250, qw=830, qh=575, qs=72, qm=(280, 56, 20),  name=(70, 1020, 44), logo=(75, 1275, 70)),
    '1x1':  dict(size=(1080, 1080), st=0.48, off=(70, 110),  qx=64, qtop=190, qw=840, qh=480, qs=68, qm=(220, 50, 10),  name=('after', 40, 40),  logo=(64, 1016, 58)),
    '9x16': dict(size=(1080, 1920), st=0.84, off=(100, 0), top=990, extend=300, qx=64, qtop=420, qw=800, qh=580, qs=78, qm=(240, 56, 250), name=(60, 1290, 42), logo=(64, 1480, 72)),
    '16x9': dict(size=(1920, 1080), st=0.92, off=(120, 150), qx=80, qtop=230, qw=860, qh=560, qs=68, qm=(240, 70, 10),  name=(80, 830, 42),  logo=(90, 1010, 66)),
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

ATTR_WD = 112.5                                    # Special Gothic Semi Expanded (the quote is Condensed, 75)

def nl_tag(c, cfg, F, P_):
    """small newsletter title tag, set beside the big quote mark (no lockup: just the name, in the brand type)"""
    nl = cfg.get('newsletter')
    if not nl: return
    title = NEWSLETTERS[nl][0]
    m, mx, my = F['qm']; sz = max(26, round(m * 0.13))
    t = text_img(title, font(800, 100, sz), P_['tag_fg'])
    bb = t.getchannel('A').getbbox(); ink = bb[3] - bb[1]
    padx, pady = round(sz * 0.45), round(sz * 0.32)
    box = Image.new('RGBA', (bb[2] - bb[0] + 2 * padx, ink + 2 * pady), P_['tag_bg'] + (255,))
    box.alpha_composite(t, (padx - bb[0], pady - bb[1]))
    qb = Q.qmark(m, BLACK).getchannel('A').getbbox()
    x = mx + qb[2] + round(m * 0.08); y = my + qb[1] + round((qb[3] - qb[1]) * 0.18)
    c.role = 'nltag'; c.alpha_composite(box, (x, y))

def attribution(c, cfg, F, qx, q_ink_bottom, gap, fg, bg, rot, seed):
    """'— NAME' on a torn strip, in Semi Expanded, set right after the quote: the gap from the quote's last line to
    the attribution's type matches the gap from the quote mark to the quote's first line"""
    sz = F['name'][2]
    txt = '\u2014 ' + cfg['author']
    n, _ = strip(txt, sz, fg=fg, bg=bg, rot=rot, seed=seed, wt=700, wd=ATTR_WD)
    a_ = np.asarray(n).astype(np.int32)
    ink = (a_[..., 3] > 200) & (a_[..., :3].sum(2) < 3 * 90)                        # the dark type on the paper
    inset = int(np.where(ink.any(1))[0][0])                                         # strip image top -> its type
    c.role = 'name'; c.alpha_composite(n, (qx - 14, round(q_ink_bottom + gap - inset)))

def logo_only(c, F, P_=None):
    """the white wordmark; the black one on light backgrounds"""
    name = 'Horizontal Logo, Black TRANSPARENT.png' if P_ and P_.get('light') else 'Horizontal Logo, White TRANSPARENT.png'
    lx, lb, lh = F['logo']; lg = ship(lh, name); c.role = 'logo'; c.alpha_composite(lg, (lx, lb - lg.height))

def C1(cfg, fmt='4x5'):
    F = C1_FMT[fmt]
    kind = 'nl-' + cfg['newsletter'] if cfg.get('newsletter') else 'bg-red'        # non-newsletter: brand red
    c = scene(kind, F['size']); P_ = palette(kind, F['size'])
    place_sticker(c, cfg, F, 1)
    words, hi, f, ls, lh = quote_lines(cfg, F['qw'], F['qh'], F['qs'], lhk=1.22)
    m, mx, my = F['qm']; qmk = Q.qmark(m, P_['qmark']); c.role = 'qmark'; c.alpha_composite(qmk, (mx, my))
    nl_tag(c, cfg, F, P_)
    lines_with_patches(c, ls, f, F['qx'], F['qtop'], lh, hi, P_['text'], hl_colour(cfg), seed=11, halo=P_['halo'])
    # spacing: quote mark -> first line, and last line -> attribution, measured on the ink
    first = text_img(' '.join(w for _, w in ls[0]), f, WHITE).getchannel('A').getbbox()
    last = text_img(' '.join(w for _, w in ls[-1]), f, WHITE).getchannel('A').getbbox()
    gap = (F['qtop'] + first[1]) - (my + qmk.getchannel('A').getbbox()[3])
    q_bottom = F['qtop'] + (len(ls) - 1) * lh + last[3]
    attribution(c, cfg, F, F['qx'], q_bottom, gap, INK, PAPER, 1.5, 3)
    logo_only(c, F, P_)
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

# ---- P1: promo card (no author) -------------------------------------------------------------------------------------
# For Bulwark+ offers (e.g. the 30-day free trial). The non-newsletter quote card (brand red, Special Gothic, one
# torn-paper emphasis) set as a clean type layout, following the appeal conventions of the article cards: the offer is
# the headline (no closing period) with the offer itself highlighted; an optional short line under it; a JOIN THE
# BULWARK tag with the wordmark at the right end of its row; no CTA button, badges or other extras. The block is
# centred in the safe area; the 4:5 keeps its bottom 170px empty for the platform's link bar.
# card.json: {"headline": "Try Bulwark+ free for 30 days", "highlight": "free for 30 days", "sub": "...",
#             "tag": "JOIN THE BULWARK"}
# area = (x, top, right, bottom) the copy stays inside; hs = headline start size; sub, tag = type sizes; logo = height
P1_FMT = {
    '4x5':  dict(size=(1080, 1350), area=(80, 110, 1000, 1180), hs=150, sub=50, tag=34, logo=62),
    '1x1':  dict(size=(1080, 1080), area=(80, 90, 1000, 990),   hs=136, sub=46, tag=32, logo=58),
    '9x16': dict(size=(1080, 1920), area=(72, 290, 940, 1480),  hs=150, sub=50, tag=36, logo=64),
    '16x9': dict(size=(1920, 1080), area=(130, 110, 1790, 970), hs=150, sub=50, tag=34, logo=62),
}

def P1(cfg, fmt='4x5'):
    F = P1_FMT[fmt]; x0, y0, x1, y1 = F['area']; qw = x1 - x0
    c = scene('bg-red', F['size'])
    # headline: the largest size (up to hs) that fits in 3 lines, ending without a lone word
    words, hi = tokens(cfg['headline'], cfg.get('highlight'))
    lhk = 1.16                                                              # room for the patch under a descender
    for sz in range(F['hs'], 40, -2):
        f = font(800, 75, sz); ls = wrap(words, f, qw - round(sz * 0.6))      # room for the patch's extra spacing
        if len(ls) <= 3 and not (len(ls) > 1 and len(ls[-1]) == 1): break
    lh = round(f.size * lhk)
    first = text_img(' '.join(w for _, w in ls[0]), f, WHITE).getchannel('A').getbbox()
    last = text_img(' '.join(w for _, w in ls[-1]), f, WHITE).getchannel('A').getbbox()
    head_h = (len(ls) - 1) * lh + last[3] - first[1]
    # the tag
    tsz = F['tag']; t = text_img(cfg.get('tag', 'JOIN THE BULWARK'), font(800, 75, tsz), WHITE); tb = t.getchannel('A').getbbox()
    px, py = round(tsz * 0.42), round(tsz * 0.3)
    tag = Image.new('RGBA', (tb[2] - tb[0] + 2 * px, tb[3] - tb[1] + 2 * py), BLACK + (255,))
    tag.alpha_composite(t, (px - tb[0], py - tb[1]))
    gap_t = round(f.size * 0.42)                                             # tag -> headline ink
    # the short line under the headline
    subs = []
    if cfg.get('sub'):
        fs = font(800, 75, F['sub']); subs = wrap(cfg['sub'].split(' '), fs, qw)
    gap_s = round(f.size * 0.34); slh = round(F['sub'] * 1.12)
    sub_h = (len(subs) * slh) if subs else 0
    total = tag.height + gap_t + head_h + (gap_s + sub_h if subs else 0)
    y = round(y0 + (y1 - y0 - total) / 2)                                    # the block, centred in the area
    c.role = 'nltag'; c.alpha_composite(tag, (x0, y))
    lg = ship(F['logo']); c.role = 'logo'; c.alpha_composite(lg, (x1 - lg.width, y + (tag.height - lg.height) // 2))
    top = y + tag.height + gap_t - first[1]
    lines_with_patches(c, ls, f, x0, top, lh, hi, WHITE, hl_colour(cfg), seed=11, halo=None)
    y = top + (len(ls) - 1) * lh + last[3] + gap_s
    for k, row in enumerate(subs):
        im = text_img(' '.join(w for _, w in row), fs, WHITE); bb = im.getchannel('A').getbbox()
        c.role = ('line', len(ls) + k); c.alpha_composite(im, (x0, y - (bb[1] if k == 0 else 0) + k * slh))
    return c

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
    if 'newsletter' not in cfg and cfg.get('source'):                # auto-fill from the article link, once
        import newsletter
        try:
            cfg['newsletter'] = newsletter.newsletter_for(cfg['source'])
            json.dump(cfg, open(path, 'w'), indent=2, ensure_ascii=False)
            print('newsletter:', cfg['newsletter'] or 'none (default red)')
        except Exception as e:
            print('could not look up the newsletter (%s); using the default red' % e)
    out = os.path.join(base, cfg.get('out', 'card'))
    fmts = sys.argv[sys.argv.index('--formats') + 1].split(',') if '--formats' in sys.argv else FORMATS
    for fn in ((P1,) if 'headline' in cfg else (C1, C2)):
        for fm in fmts:
            fn(cfg, fm).flatten().convert('RGB').save(f'{out}_{fn.__name__}_{fm}.png'); print('wrote', f'{out}_{fn.__name__}_{fm}.png')
