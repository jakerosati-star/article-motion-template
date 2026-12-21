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
    if kind == 'bg-red':                                   # the brand red, toned down a touch (a little darker, less hot)
        a = np.asarray(t.convert('RGB')).astype(np.float32); g = a.mean(2, keepdims=True)
        t = Image.fromarray(np.clip((g + (a - g) * 0.9) * 0.9, 0, 255).astype(np.uint8))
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
        groups = []                                          # one patch per highlighted run on this line
        for p_ in pos:
            if not p_[3]: continue
            if groups and p_[1] == groups[-1][-1][1] + 1: groups[-1].append(p_)
            else: groups.append([p_])
        for gi, runs in enumerate(groups):
            x0 = runs[0][0]; x1 = runs[-1][0] + text_len(runs[-1][2], f)
            txt = ' '.join(p[2] for p in runs); bb = text_img(txt, f, BLACK).getchannel('A').getbbox()
            p, _ = paper(round(x1 - x0) + 2 * padx, (bb[3] - bb[1]) + 2 * pady, PAPER, rough=min(5, max(3, f.size // 16)), seed=seed + li + 7 * gi)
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

def hi_runs(hi):
    """contiguous runs of highlighted word indices (a card can have more than one highlight)"""
    runs = []
    for i in sorted(hi):
        if runs and i == runs[-1][-1] + 1: runs[-1].append(i)
        else: runs.append([i])
    return runs

def wrap_keep(words, hi, f, width, keep=4):
    """wrap, but keep each short highlighted phrase (up to `keep` words, default 4; card option "keep_words") on one line, so it gets one paper patch.
    keep=False ("highlight_wrap": true) lets a short phrase break across lines like any other text"""
    runs = [r for r in hi_runs(hi) if len(r) <= keep] if keep else []
    lines, cur = [], []
    for i, w in enumerate(words):
        test = ' '.join(x for _, x in cur + [(i, w)])
        run = next((r for r in runs if i == r[0]), None)
        if run and cur:                                    # would the whole phrase fit on this line? if not, break now
            whole = ' '.join(x for _, x in cur) + ' ' + ' '.join(words[j] for j in run)
            if text_len(whole, f) > width: lines.append(cur); cur = [(i, w)]; continue
        inside = any(r[0] < i <= r[-1] for r in runs)
        if cur and text_len(test, f) > width and not inside: lines.append(cur); cur = [(i, w)]
        else: cur.append((i, w))
    if cur: lines.append(cur)
    return lines

def tokens_multi(quote, highlight):
    """Q.tokens for one highlight phrase or a list of them. A phrase may end inside a glued token (an ellipsis glued to
    the next word, "candidate. . . I", or an em dash, "shamelessness—to"): that token is split there so the patch
    stops at the phrase's last word"""
    _b = lambda w: Q._bare(w).rstrip('\u2014')
    phrases = [h for h in (highlight if isinstance(highlight, list) else [highlight]) if h]
    words, _ = tokens(quote, None)
    def split_at(words, ph):
        last = _b(ph.split(' ')[-1])
        out = []
        for w in words:
            done = False
            for sep in ('\u00a0', '\u2014'):
                if sep in w and not done:
                    parts = w.split(sep)
                    for k in range(1, len(parts)):
                        left = sep.join(parts[:k]) + (sep if sep == '\u2014' else '')
                        right = sep.join(parts[k:])
                        if _b(left) == last and right:
                            if sep == '\u00a0' and k == 1 and left.endswith('.'):   # "candidate. . . I": the ellipsis
                                left, right = left[:-1], '.' + sep + right               # stays whole, after the patch
                            out += [left, right]; done = True; break
            if not done: out.append(w)
        return out
    hi = set()
    for ph in phrases:
        hw = [_b(w) for w in ph.split(' ')]
        for attempt in (words, split_at(words, ph)):
            m = [i for i in range(len(attempt) - len(hw) + 1) if [_b(w) for w in attempt[i:i + len(hw)]] == hw]
            if m:
                if attempt is not words: words = attempt; hi = set()   # re-find earlier phrases on the new tokens
                hi |= set(range(m[0], m[0] + len(hw))); break
        else: continue
        for ph2 in phrases[:phrases.index(ph)]:
            hw2 = [_b(w) for w in ph2.split(' ')]
            m2 = [i for i in range(len(words) - len(hw2) + 1) if [_b(w) for w in words[i:i + len(hw2)]] == hw2]
            if m2: hi |= set(range(m2[0], m2[0] + len(hw2)))
    return words, hi

def quote_lines(cfg, width, max_h, start, wt=700, lhk=1.06):
    """fit the quote (a short highlight kept on one line); then avoid a lone word on the last line by easing the size
    down a little (up to 12%)"""
    words, hi = tokens_multi(cfg['quote'], cfg.get('highlight'))
    keep = 0 if cfg.get('highlight_wrap') else int(cfg.get('keep_words', 4))   # longest phrase kept on one line
    words = words[:-1] + [words[-1] + '\u201d']          # closing quote mark hangs on the last word
    for sz in range(start, 28, -1):
        f = font(wt, 75, sz); ls = wrap_keep(words, hi, f, width, keep)
        if len(ls) * round(sz * lhk) <= max_h: break
    s0 = f.size
    while len(ls) > 1 and len(ls[-1]) == 1 and f.size > s0 * 0.88:
        f = font(wt, 75, f.size - 1); ls = wrap_keep(words, hi, f, width, keep)
    return words, hi, f, ls, round(f.size * lhk)

def load_cut(cfg, scale, extend=0):
    """the person cut-out; extend > 0 continues the bottom (the photo's cropped torso) downward by that many px of
    the final size, so a sticker placed high still runs off the bottom of the frame. The fill is the bottom rows'
    colour smoothed sideways (repeating a raw row smears every detail into vertical streaks), blended into the photo
    over a band, with fine grain so it matches the photo's texture"""
    c = Image.open(os.path.join(HERE, 'cutouts', cfg['headshot'] + '.png')).convert('RGBA')
    scale *= 1000 / max(c.size)                           # the layouts are tuned for 1000px headshots; smaller ones scale up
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

RED_BGS = ('bg-red', 'nl-morning-shots', 'nl-hollywood')       # red backgrounds: black emphasis type

def hl_colour(cfg, kind=None):
    """emphasis type on the torn paper: Bulwark red by default, black on the red backgrounds (red on red reads
    weakly); a card can set "highlight_color" to "red", "ink" or a hex"""
    v = cfg.get('highlight_color', 'ink' if kind in RED_BGS else 'red')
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
    hs = 1.0 if kind == 'bg-red' else 1.6                             # a lighter shadow on the brand red
    return dict(halo=((0, 0, 0), hs) if mid else None, text=INK if light else WHITE, qmark=(PAPER if dark else (INK if light else BLACK)),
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
    '16x9': dict(size=(1920, 1080), st=0.74, off=(110, 150), qx=90, qtop=230, qw=1130, qh=500, qs=104, qm=(240, 70, 10),  name=(80, 820, 42),  logo=(90, 1010, 66)),
}
# no photo (anonymous speakers, e.g. focus-group participants): the quote takes the room the sticker had
C1_NOPHOTO = {
    '4x5':  dict(qw=930, qh=760, qs=104),
    '1x1':  dict(qw=940, qh=600, qs=96),
    '9x16': dict(qw=866, qh=860, qs=104),
    '16x9': dict(qw=1700, qh=560, qs=104),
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

def chin_offset(cfg, F):
    """how far below the sticker's top edge the chin sits, at this format's scale. The neck is the narrowest row of
    the silhouette between 45% and 90% of the way down (head above, shoulders below); the chin is just above it."""
    a = np.asarray(Image.open(os.path.join(HERE, 'cutouts', cfg['headshot'] + '.png')).convert('RGBA'))[..., 3] > 128
    rows = np.where(a.any(1))[0]; t, b = rows[0], rows[-1]; H_ = b - t
    w = np.array([(np.flatnonzero(r)[-1] - np.flatnonzero(r)[0]) if r.any() else 0 for r in a])
    lo, hi = t + int(.45 * H_), t + int(.9 * H_); neck = lo + int(np.argmin(w[lo:hi]))
    scale = F['st'] * 1000 / max(a.shape)
    return 26 * 3 + 10 + (neck - t - 0.05 * H_) * scale        # sticker pad (border x3) + shadow blur, then the chin

def C1(cfg, fmt='4x5', _k=1.0):
    F = dict(C1_FMT[fmt])
    photo = bool(cfg.get('headshot'))
    if not photo: F.update(C1_NOPHOTO[fmt])
    if _k < 1: F['qs'] = round(F['qs'] * _k); F['qh'] = round(F['qh'] * _k)
    kind = 'nl-' + cfg['newsletter'] if cfg.get('newsletter') else 'bg-red'        # non-newsletter: brand red
    c = scene(kind, F['size']); P_ = palette(kind, F['size'])
    if photo: place_sticker(c, cfg, F, 1)
    words, hi, f, ls, lh = quote_lines(cfg, F['qw'], F['qh'], F['qs'], lhk=1.22)
    m, mx, my = F['qm']; qmk = Q.qmark(m, P_['qmark']); c.role = 'qmark'; c.alpha_composite(qmk, (mx, my))
    nl_tag(c, cfg, F, P_)
    lines_with_patches(c, ls, f, F['qx'], F['qtop'], lh, hi, P_['text'], hl_colour(cfg, kind), seed=11, halo=P_['halo'])
    # spacing: quote mark -> first line, and last line -> attribution, measured on the ink
    first = text_img(' '.join(w for _, w in ls[0]), f, WHITE).getchannel('A').getbbox()
    last = text_img(' '.join(w for _, w in ls[-1]), f, WHITE).getchannel('A').getbbox()
    gap = (F['qtop'] + first[1]) - (my + qmk.getchannel('A').getbbox()[3])
    q_bottom = F['qtop'] + (len(ls) - 1) * lh + last[3]
    attribution(c, cfg, F, F['qx'], q_bottom, gap, INK, PAPER, 1.5, 3)
    nm = [l for l in c.layers if l[0] == 'name'][-1]                 # the name strip must clear the logo
    if nm[2][1] + nm[1].height > F['logo'][1] - F['logo'][2] - 16 and nm[2][0] < F['logo'][0] + 6 * F['logo'][2] and _k > 0.72:
        return C1(cfg, fmt, round(_k - 0.04, 2))
    if 'top' in F and photo:                          # 9:16: keep the face above the caption overlay and the name off it
        nm = [l for l in c.layers if l[0] == 'name'][-1]; clear = nm[2][1] + nm[1].height + 10
        chin_max = F.get('chin_max', 1480)
        y = max(clear, min(F['top'], chin_max - chin_offset(cfg, F)))
        if y + chin_offset(cfg, F) > chin_max:        # the name is in the way: a slightly smaller photo, right under it
            pad = 26 * 3 + 10; st_ = F['st'] * (chin_max - y - pad) / (chin_offset(cfg, F) - pad)
            if st_ < F['st'] * 0.7 and _k > 0.76: return C1(cfg, fmt, round(_k - 0.04, 2))
            st_ = max(st_, F['st'] * 0.7)
            G = dict(F, st=st_, extend=round(F.get('extend', 0) * F['st'] / st_))
            stk, _ = sticker(load_cut(cfg, G['st'], G['extend']), border=26, seed=1)
            c.layers = [l for l in c.layers if l[0] != 'sticker']
            c.layers.insert(1, ('sticker', stk.convert('RGBA'), (F['size'][0] - stk.width + F['off'][0], y)))
        else:
            for k, (r_, im_, xy_) in enumerate(c.layers):
                if r_ == 'sticker': c.layers[k] = (r_, im_, (xy_[0], y))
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

# ---- Promo cards (no author): P1 black appeal, P2 split, P3 light -------------------------------------------------
# For Bulwark+ offers (the 30-day free trial). Chosen by the user from five directions (explore_promo.py X1, X3, X5).
# All follow the article cards' appeal conventions: the offer is the headline (no closing period) and it starts its
# own line, highlighted; an optional short line under it; a JOIN THE BULWARK tag; no CTA button, badges or extras.
# The 4:5 keeps its bottom 170px empty for the link bar. Animation (collage_anim.py): frame 0 shows the tag, the logo
# and the first headline line; the offer lands with its highlight, then the short line; nothing fades out.
# card.json: {"headline": "Try Bulwark+ free for 30 days", "highlight": "free for 30 days", "sub": "...",
#             "tag": "JOIN THE BULWARK"}
NEON = (0xFF, 0xF2, 0x00)                 # the appeal highlight (article cards)
DARK = (17, 17, 17)
PROMO_LAYOUTS = ('P1', 'P3')            # P2 (split) kept for reference; the user dropped it

def promo_tag(txt, size, bgc, fg=WHITE):
    t = text_img(txt, font(800, 75, size), fg); b = t.getchannel('A').getbbox(); px, py = round(size * .42), round(size * .3)
    box = Image.new('RGBA', (b[2] - b[0] + 2 * px, b[3] - b[1] + 2 * py), tuple(bgc) + (255,))
    box.alpha_composite(t, (px - b[0], py - b[1])); return box

def promo_lines(words, hi, width, start, max_lines=3):
    """the largest size that fits; the highlight starts its own line, so the offer is never split from its lead-in"""
    cut = min(hi) if hi else 0
    for sz in range(start, 30, -2):
        f = font(800, 75, sz)
        ls = (wrap(words[:cut], f, width) if cut else []) + [[(i + cut, w) for i, w in l] for l in wrap(words[cut:], f, width)]
        if len(ls) <= max_lines and not (len(ls) > 1 and len(ls[-1]) == 1): break
    return f, ls

def promo_headline(c, cfg, x, y, width, start, col, mode, hicol, lhk=1.12):
    """the headline from ink-top y. mode 'marker': a flat neon box behind the offer, type turning black (appeal
    style); 'text': the offer's type turns hicol. Roles: ('line', n), ('patch', n), ('hiplain', n), ('hi', n).
    Returns (ink bottom, number of lines)."""
    words, hi = tokens(cfg['headline'], cfg.get('highlight'))
    f, ls = promo_lines(words, hi, width - round(start * .3), start)
    lh = round(f.size * lhk); sp = text_len(' ', f)
    asc = text_img('Hx', f, WHITE).getchannel('A').getbbox(); top = y - asc[1]
    for li, ln in enumerate(ls):
        ly = top + li * lh; run = [(i, w) for i, w in ln if i in hi]
        if run and mode == 'marker':
            x0 = x + sum(text_len(w, f) + sp for i, w in ln[:ln.index(run[0])]); x1 = x0 + text_len(' '.join(w for _, w in run), f)
            px, py = round(f.size * .12), round(f.size * .06)
            y0_, y1_ = ly + asc[1] - py, ly + asc[3] + py + round(f.size * .08)
            m = Image.new('RGBA', (round(x1 - x0 + 2 * px) + 8, round(y1_ - y0_) + 8), (0, 0, 0, 0))
            ImageDraw.Draw(m).polygon([(0, 4), (m.width - 4, 0), (m.width - 8, m.height - 8), (2, m.height - 5)], fill=tuple(hicol) + (255,))
            c.role = ('patch', li); c.alpha_composite(m, (round(x0 - px), round(y0_)))
        cx = x
        for i, w in ln:
            if i in hi:
                c.role = ('hiplain', li); c.alpha_composite(text_img(w, f, col), (round(cx), ly))
                c.role = ('hi', li); c.alpha_composite(text_img(w, f, BLACK if mode == 'marker' else hicol), (round(cx), ly))
            else:
                c.role = ('line', li); c.alpha_composite(text_img(w, f, col), (round(cx), ly))
            cx += text_len(w, f) + sp
    return top + (len(ls) - 1) * lh + asc[3], len(ls)

def substack_wordmark(h, col):
    """Substack's wordmark with its flag (substack.com/brand, logos/substack-wordmark.png), one colour, h tall"""
    a = Image.open(os.path.join(HERE, 'logos', 'substack-wordmark.png')).convert('RGBA')
    a = a.crop(a.getbbox()); a = a.resize((round(a.width * h / a.height), h), Image.LANCZOS)
    wm = Image.new('RGBA', a.size, tuple(col) + (0,)); wm.putalpha(a.getchannel('A')); return wm

def promo_sub(c, cfg, x, y, size, col, width, n0):
    """the short line under the headline, followed on the same line by 'Subscribe on [Substack wordmark]' as if it
    were the next sentence (a reminder that Bulwark+ is a Substack subscription; "substack": false drops it). The
    wordmark's 'substack' matches the type's ascender height and sits on its baseline. The size eases down (to 75%)
    to keep it all on one line; past that, 'Subscribe on [logo]' wraps as one unit. Roles ('line', n0 + k)."""
    def build(sz):
        f = font(700, 75, sz); sp = round(text_len(' ', f))
        base = text_img('x', f, col).getchannel('A').getbbox()[3]           # baseline, in text_img's coordinates
        asc = base - text_img('b', f, col).getchannel('A').getbbox()[1]      # ascender height
        units = [text_img(w, f, col) for w in cfg.get('sub', '').split()]
        if cfg.get('substack', True):
            lab = text_img('Subscribe on', f, col); wm = substack_wordmark(asc, col)
            lx = round(text_len('Subscribe on', f) + sp * 1.5)               # a little air before the flag
            u = Image.new('RGBA', (lx + wm.width + 4, max(lab.height, base + 2)), (0, 0, 0, 0))
            u.alpha_composite(lab); u.alpha_composite(wm, (lx, base - asc)); units.append(u)
        rows, cur, cw = [], [], 0
        for u in units:
            w_ = u.getchannel('A').getbbox()[2]
            if cur and cw + sp + w_ > width: rows.append(cur); cur, cw = [], 0
            cur.append(u); cw += (sp if cw else 0) + w_
        if cur: rows.append(cur)
        return rows, sp
    sz = size
    rows, sp = build(sz)
    while len(rows) > 1 and sz > size * 0.75: sz -= 1; rows, sp = build(sz)
    if len(rows) > 1: rows, sp = build(size)
    for k, row in enumerate(rows):
        H_ = max(u.height for u in row); W_ = sum(u.getchannel('A').getbbox()[2] for u in row) + sp * (len(row) - 1) + 8
        line = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); cx = 0
        for u in row: line.alpha_composite(u, (cx, 0)); cx += u.getchannel('A').getbbox()[2] + sp
        bb = line.getchannel('A').getbbox()
        c.role = ('line', n0 + k); c.alpha_composite(line, (x, y - bb[1]))
        y += bb[3] - bb[1] + round(sz * .32)
    return y

def promo_logo(c, name, h, x, y):
    lg = ship(h, name); c.role = 'logo'; c.alpha_composite(lg, (x, y)); return lg

# per-format geometry (4:5 only so far; the other sizes are made once a direction is approved)
# x / xr = left / right margins; y = top of the tag row; ly = P3's logo top; hs = headline start size.
# 9:16 keeps everything inside y 250-1500 and clear of the right 140px.
P1_FMT = {
    '4x5':  dict(size=(1080, 1350), x=80, xr=80, y=330, tag=38, logo=62, hs=176, gap=70, sub=58, ss=(1000, 1120, 44)),
    '1x1':  dict(size=(1080, 1080), x=80, xr=80, y=250, tag=36, logo=58, hs=168, gap=60, sub=54, ss=(1000, 1000, 40)),
    '9x16': dict(size=(1080, 1920), x=72, xr=160, y=600, tag=38, logo=62, hs=168, gap=70, sub=58, ss=(920, 1460, 46)),
    '16x9': dict(size=(1920, 1080), x=140, xr=140, y=250, tag=40, logo=66, hs=200, gap=72, sub=62, ss=(1780, 1000, 46)),
}
P2_FMT = {'4x5': dict(size=(1080, 1350), x=80, split=560, logo=330, tag=34, hs=128, sub=44)}
P3_FMT = {
    '4x5':  dict(size=(1080, 1350), x=80, xr=80, ly=110, y=380, tag=36, logo=64, hs=160, sub=54, ss=(1000, 1120, 44)),
    '1x1':  dict(size=(1080, 1080), x=80, xr=80, ly=90, y=300, tag=34, logo=60, hs=156, sub=52, ss=(1000, 1000, 40)),
    '9x16': dict(size=(1080, 1920), x=72, xr=160, ly=300, y=640, tag=36, logo=64, hs=156, sub=54, ss=(920, 1460, 46)),
    '16x9': dict(size=(1920, 1080), x=140, xr=140, ly=90, y=320, tag=38, logo=64, hs=196, sub=60, ss=(1780, 1000, 46)),
}

def substack_lockup(h, col):
    """'Subscribe on' + the Substack wordmark (flag and name), one colour, h = the wordmark's height. The wordmark is
    Substack's own (substack.com/brand, logos/substack-wordmark.png), recoloured to one colour for the black-and-white
    treatment. A reminder that Bulwark+ is a Substack subscription (readers write in confused about the platform)."""
    a = Image.open(os.path.join(HERE, 'logos', 'substack-wordmark.png')).convert('RGBA')
    a = a.crop(a.getbbox()); a = a.resize((round(a.width * h / a.height), h), Image.LANCZOS)
    wm = Image.new('RGBA', a.size, tuple(col) + (0,)); wm.putalpha(a.getchannel('A'))
    lab = text_img('Subscribe on', font(700, 75, round(h * 0.92)), col); lb = lab.getchannel('A').getbbox()
    gap = round(h * 0.32); W_ = lb[2] - lb[0] + gap + wm.width; H_ = max(h, lb[3] - lb[1])
    out = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    out.alpha_composite(lab, (-lb[0], H_ - (lb[3] - lb[1]) - lb[1]))     # the label sits on the wordmark's baseline
    out.alpha_composite(wm, (W_ - wm.width, H_ - wm.height)); return out

def place_substack(c, cfg, F, col):
    if not cfg.get('substack', True) or 'ss' not in F: return
    rx, by, h = F['ss']; lk = substack_lockup(h, col); c.role = 'logo'; c.alpha_composite(lk, (rx - lk.width, by - lk.height))

def P1(cfg, fmt='4x5'):
    """black appeal: brand black, red tag with the white wordmark at the end of its row, neon-yellow marker"""
    F = P1_FMT[fmt]; CW, CH = F['size']; x, y = F['x'], F['y']
    c = scene('bg-black', F['size'])
    t = promo_tag(cfg.get('tag', 'JOIN THE BULWARK'), F['tag'], RED); c.role = 'nltag'; c.alpha_composite(t, (x, y))
    xr = F['xr']; lg = ship(F['logo']); c.role = 'logo'; c.alpha_composite(lg, (CW - xr - lg.width, y + (t.height - lg.height) // 2))
    b, n = promo_headline(c, cfg, x, y + t.height + F['gap'], CW - x - xr, F['hs'], WHITE, 'marker', NEON)
    promo_sub(c, cfg, x, b + round(F['sub'] * 1.1), F['sub'], WHITE, CW - x - xr, n)
    return c

def P2(cfg, fmt='4x5'):
    """split: brand red panel with the big stacked wordmark, a red rule, the offer on black below"""
    F = P2_FMT[fmt]; CW, CH = F['size']; x, sp = F['x'], F['split']
    c = scene('bg-black', F['size'])
    c.role = 'bg'; c.alpha_composite(texture(CW, sp, kind='bg-red'), (0, 0))
    c.alpha_composite(Image.new('RGBA', (CW, 8), RED + (255,)), (0, sp))
    lg = ship(F['logo'], 'Stacked Logo, White TRANSPARENT.png'); c.role = 'logo'; c.alpha_composite(lg, ((CW - lg.width) // 2, (sp - lg.height) // 2))
    t = promo_tag(cfg.get('tag', 'JOIN THE BULWARK'), F['tag'], RED); c.role = 'nltag'; c.alpha_composite(t, (x, sp + 64))
    b, n = promo_headline(c, cfg, x, sp + 64 + t.height + 44, CW - 2 * x, F['hs'], WHITE, 'marker', NEON)
    promo_sub(c, cfg, x, b + round(F['sub'] * 0.95), F['sub'], WHITE, CW - 2 * x, n)
    return c

def P3(cfg, fmt='4x5'):
    """light: off-white page, ink type, the offer in red, the black-and-red wordmark, a red bar along the top"""
    F = P3_FMT[fmt]; CW, CH = F['size']; x, y = F['x'], F['y']
    c = Q.Scene(F['size'], (244, 241, 234))
    a = np.zeros((CH, CW, 3), np.float32) + np.float32((244, 241, 234)) + np.random.default_rng(1).normal(0, 2.2, (CH, CW, 1))
    c.role = 'bg'; c.alpha_composite(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert('RGBA'))
    c.alpha_composite(Image.new('RGBA', (CW, 18), RED + (255,)), (0, 0))
    promo_logo(c, 'Horizontal Logo, Black and Red TRANSPARENT.png', F['logo'], x, F['ly'])
    t = promo_tag(cfg.get('tag', 'JOIN THE BULWARK'), F['tag'], RED); c.role = 'nltag'; c.alpha_composite(t, (x, y))
    w_ = CW - x - F['xr']
    b, n = promo_headline(c, cfg, x, y + t.height + 56, w_, F['hs'], DARK, 'text', RED, lhk=1.04)
    promo_sub(c, cfg, x, b + round(F['sub'] * 1.1), F['sub'], DARK, w_, n)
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
    for fn in ((P1, P3) if 'headline' in cfg else (C1, C2) if cfg.get('headshot') else (C1,)):   # C2 needs a photo
        for fm in fmts:
            fn(cfg, fm).flatten().convert('RGB').save(f'{out}_{fn.__name__}_{fm}.png'); print('wrote', f'{out}_{fn.__name__}_{fm}.png')
