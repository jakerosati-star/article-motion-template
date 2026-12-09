"""Pull-quote share cards (static PNGs) in 4x5, 1x1, 9x16 and 16x9.
  A2 = author spotlight: the author's headshot with its studio backdrop swapped for a texture or colour (no cut-out),
       a black rule running into a bordered name tag, the logo above the name, the quote on the red panel
  B2 = quote center stage: the full red field with the same type, logo and name tag
Usage: python3 quote_card.py <card.json> [--formats 4x5,1x1]   (writes next to the json)
card.json: {"quote": "...", "highlight": "phrase within the quote", "author": "NAME", "headshot": "slug or path",
            "layouts": ["A2-poster+logotop", "B2"], "formats": [...], "out": "prefix"}
Headshots must be a grey subject on a flat studio colour (the backdrop swap relies on it)."""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from render_card import font, text_img, text_len

W, H = 1080, 1350
RED = (228, 0, 43); WHITE = (255, 255, 255); BLACK = (0, 0, 0)
LOGO = os.path.join(ROOT, 'BW Logos (transparent)')

def logo(name, h, alpha=1.0):
    im = Image.open(os.path.join(LOGO, name)).convert('RGBA'); im = im.crop(im.getbbox())
    im = im.resize((round(im.width * h / im.height), h), Image.LANCZOS)
    if alpha < 1: im.putalpha(im.getchannel('A').point(lambda v: int(v * alpha)))
    return im

def _bare(w):
    """a word for matching the highlight: no punctuation, and no ellipsis glued on with non-breaking spaces"""
    return w.replace('\u00a0', ' ').strip(' .,;:!?“”"…')

def tokens(quote, highlight):
    q = quote.replace(' . . .', ' . . .').replace('. . . ', '. . . ')
    words = q.split(' ')
    hw = highlight.replace(' . . .', ' . . .').split(' ') if highlight else []
    hi = set()
    for i in range(len(words) - len(hw) + 1):
        if hw and [_bare(w) for w in words[i:i + len(hw)]] == [_bare(w) for w in hw]:
            hi = set(range(i, i + len(hw))); break
    return words, hi

def wrap(words, f, width):
    lines, cur = [], []
    for i, w in enumerate(words):
        test = ' '.join(x for _, x in cur + [(i, w)])
        if cur and text_len(test, f) > width: lines.append(cur); cur = [(i, w)]
        else: cur.append((i, w))
    if cur: lines.append(cur)
    return lines

def fit(words, wt, wd, width, max_h, start, lh_k):
    s = start
    while s > 28:
        f = font(wt, wd, s); ls = wrap(words, f, width)
        if len(ls) * round(s * lh_k) <= max_h: return f, ls
        s -= 1
    return f, ls

def draw_lines(c, lines, f, x, y, lh, col, hi, hicol):
    """each line is its own layer ('line', n); highlighted words are drawn twice: plain ('hiplain', n), shown until
    the highlight sweeps through, and in the highlight colour ('hi', n)"""
    sp = text_len(' ', f)
    for li, ln in enumerate(lines):
        cx = x
        for i, w in ln:
            xy = (round(cx), round(y + li * lh))
            if i in hi:
                c.role = ('hiplain', li); c.alpha_composite(text_img(w, f, col), xy)
                c.role = ('hi', li); c.alpha_composite(text_img(w, f, hicol), xy)
            else:
                c.role = ('line', li); c.alpha_composite(text_img(w, f, col), xy)
            cx += text_len(w, f) + sp

class Scene:
    """Records what a layout draws as separate tagged layers (role, RGBA image, position), so the same layout code
    makes the static PNG (flatten) and the animation (anim.py moves each role over time)."""
    def __init__(self, size, bg):
        self.size, self.bg, self.layers, self.role = size, bg, [], None
    def alpha_composite(self, im, xy=(0, 0)): self.layers.append((self.role, im.convert('RGBA'), tuple(int(v) for v in xy)))
    def paste(self, im, xy=(0, 0)): self.alpha_composite(im, xy)
    def flatten(self, skip=('hiplain',)):
        c = Image.new('RGBA', self.size, self.bg)
        for role, im, xy in self.layers:
            if (role[0] if isinstance(role, tuple) else role) in skip: continue
            c.alpha_composite(im, xy)
        return c

def rect(c, box, fill):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    c.alpha_composite(Image.new('RGBA', (x1 - x0 + 1, y1 - y0 + 1), fill), (x0, y0))

def qmark(size, col): return text_img('“', font(800, 75, size), col)

def headshot_path(cfg):
    hs = cfg['headshot']
    return hs if os.path.exists(hs) else os.path.join(ROOT, 'headshots', hs + '.jpg')

BG_HUES = {'red': RED, 'deep': (150, 0, 28)}
BGDIR = os.path.join(ROOT, 'BACKGROUNDS')
TEXTURES = {'poster': os.path.join(HERE, 'textures', 'red-poster-wall.jpg'),          # = the brand dark-red background
            'bg-red': os.path.join(BGDIR, 'BULWARK-BACKGROUND-RED.jpg'), 'bg-darkred': os.path.join(BGDIR, 'BULWARK-BACKGROUND-DARK-RED.jpg'),
            'bg-black': os.path.join(BGDIR, 'BULWARK-BACKGROUND-BLACK.jpg'), 'bg-grey': os.path.join(BGDIR, 'BULWARK-BACKGROUND-GREY.jpg')}

def backdrop_fill(kind, w, h):
    """the photo segment's background: a flat colour, or a texture cropped (cover) to w x h"""
    if kind in TEXTURES:
        t = Image.open(TEXTURES[kind]).convert('RGB'); s = max(w / t.width, h / t.height)
        t = t.resize((round(t.width * s), round(t.height * s)), Image.LANCZOS)
        return t.crop(((t.width - w) // 2, (t.height - h) // 2, (t.width - w) // 2 + w, (t.height - h) // 2 + h))
    return Image.new('RGB', (w, h), BG_HUES[kind])

def swap_backdrop(im, src_bg, fill):
    """grey subject on a flat studio colour: each pixel = (1-k)*grey + k*src_bg. Replace the k*src_bg part with the
    same share of the new backdrop (per pixel, so a texture works too); soft hair edges blend into it naturally"""
    a = np.asarray(im.convert('RGB')).astype(np.float32); S = np.float32(src_bg); F = np.asarray(fill).astype(np.float32)
    k = np.clip((a.max(2) - a.min(2)) / (S.max() - S.min()), 0, 1)[..., None]
    return Image.fromarray(np.clip(a - k * S + k * F, 0, 255).astype(np.uint8))


LINE = 6                                                             # the black rule / tag border weight

def tag_width(cfg, size):
    return text_img(cfg['author'], font(800, 80, size), RED).width + 2 * round(size * 0.45)

def avatar(cfg, d):
    """round author photo with a white outline, as on the animated article cards; the studio backdrop is swapped
    for the same poster-wall texture as A2's photo"""
    big = d * 4
    src = Image.open(headshot_path(cfg)).convert('RGB'); S0 = tuple(int(v) for v in np.asarray(src)[5, 5])
    ph = swap_backdrop(src, S0, backdrop_fill('poster', src.width, src.height)).resize((big, big), Image.LANCZOS)
    m = Image.new('L', (big, big), 0); ImageDraw.Draw(m).ellipse((0, 0, big - 1, big - 1), fill=255)
    av = Image.new('RGBA', (big, big), (0, 0, 0, 0)); av.paste(ph, (0, 0), m)
    ImageDraw.Draw(av).ellipse((2, 2, big - 3, big - 3), outline=(255, 255, 255, 255), width=round(big * 0.035))
    return av.resize((d, d), Image.LANCZOS)

def byline(c, cfg, x, bottom, size, logo_h, align='left', photo=False):
    """the attribution block: logo above [round photo +] bordered name tag. x is the left edge (align='left') or the
    right edge (align='right'); bottom is the bottom of the name tag. Returns the block's top y."""
    th = round(size * 1.25); tw = tag_width(cfg, size)
    d = th + 2 * LINE + round(size * 0.9) if photo else 0                # photo a bit taller than the tag
    gap = round(size * 0.4) if photo else 0
    left = x if align == 'left' else x - (d + gap + tw + LINE)
    if photo:
        cy = bottom - th // 2
        c.role = 'avatar'; c.alpha_composite(avatar(cfg, d), (left, cy - d // 2))
    tx, ty, _, _ = name_tag(c, cfg, left + d + gap + (LINE if photo else 0), bottom, size, 'bottom')
    top = min(ty - LINE, bottom - th // 2 - d // 2) if photo else ty - LINE
    lg = logo('Horizontal Logo, White TRANSPARENT.png', logo_h)
    lx = left if align == 'left' else x - lg.width
    c.role = 'logo'; c.alpha_composite(lg, (lx, top - 24 - lg.height))
    return top - 24 - lg.height

def attribution_br(c, cfg, right, bottom, size, logo_h, photo=False):
    """bottom-right attribution (16:9): the logo above the name, right-aligned"""
    return byline(c, cfg, right, bottom, size, logo_h, 'right', photo)

def name_tag(c, cfg, x, y, size, anchor='mid'):
    """white tag with a black border the same weight as the rule, so the rule runs straight into it.
    anchor: 'mid' (y = vertical centre), 'bottom' (y = bottom edge), 'center' (x, y = centre)"""
    fT = font(800, 80, size); t = text_img(cfg['author'], fT, RED); c.role = 'tag'
    pad = round(size * 0.45); tw, th = t.width + 2 * pad, round(size * 1.25)
    if anchor in ('mid', 'center'): y -= th // 2
    if anchor == 'bottom': y -= th
    if anchor == 'center': x -= tw // 2
    rect(c, [x - LINE, y - LINE, x + tw + LINE - 1, y + th + LINE - 1], BLACK)
    rect(c, [x, y, x + tw - 1, y + th - 1], WHITE)
    c.alpha_composite(t, (x + pad, y + round(size * 0.08)))
    return x, y, tw, th

# ---- A2 ------------------------------------------------------------------------------------------------------------
# split: where the photo segment ends (y; x for the side-by-side 16:9). s: headshot scale. ph: photo position
# ('c' = centred in the segment). The quote panel: left qx, right margin qr, top offset qtop, bottom margin qbot.
# 9:16 keeps text, logo and face out of the platform safe zone (top 250, bottom 420, right 140).
A2_FMT = {
    '4x5':  dict(size=(1080, 1350), split=560,  s=0.70, ph=('c', 0),   tag=36, logo=70, qm=170, qtop=160, qx=70,  qr=70,  qbot=80,  q=84),
    '1x1':  dict(size=(1080, 1080), split=470,  s=0.60, ph=('c', 0),   tag=32, logo=58, qm=130, qtop=125, qx=64,  qr=64,  qbot=60,  q=72),
    '9x16': dict(size=(1080, 1920), split=860,  s=0.85, ph=('c', 200), tag=40, logo=80, qm=170, qtop=150, qx=64,  qr=140, qbot=420, q=92),
    '16x9': dict(size=(1920, 1080), split=760,  s=1.00, ph=(-120, 80), tag=36, logo=64, qm=150, qtop=150, qx=860, qr=80,  qbot=90,  q=80, side=True),
}

def A2(cfg, variant, fmt='4x5'):
    """variant: '<backdrop>' or '<backdrop>+logotop'  (backdrop: red, deep, poster)"""
    kind, _, opt = variant.partition('+'); F = A2_FMT[fmt]; CW, CH = F['size']; side = F.get('side')
    c = Scene((CW, CH), BLACK)
    SP = F['split']; PW, PH = (SP, CH) if side else (CW, SP)
    src = Image.open(headshot_path(cfg)).convert('RGB')
    S0 = tuple(int(v) for v in np.asarray(src)[5, 5])               # the studio backdrop colour (top-left corner)
    src = src.resize((round(src.width * F['s']), round(src.height * F['s'])), Image.LANCZOS)
    px = (PW - src.width) // 2 if F['ph'][0] == 'c' else F['ph'][0]; py = F['ph'][1]
    # one backdrop image covers the segment and the photo, so the swapped-in background lines up with no seam
    x0, y0 = min(0, px), min(0, py)
    big = backdrop_fill(kind, max(PW, px + src.width) - x0, max(PH, py + src.height) - y0)
    ph = swap_backdrop(src, S0, big.crop((px - x0, py - y0, px - x0 + src.width, py - y0 + src.height)))
    big.paste(ph, (px - x0, py - y0)); c.role = 'photo'; c.paste(big.crop((-x0, -y0, -x0 + PW, -y0 + PH)), (0, 0))
    lg = logo('Horizontal Logo, White TRANSPARENT.png', F['logo'])
    if side:                                                         # 16:9: photo left, vertical rule, quote right
        c.role = 'panel'; rect(c, [SP, 0, CW - 1, CH - 1], RED); c.role = 'rule'; rect(c, [SP - LINE // 2, 0, SP + LINE // 2 - 1, CH - 1], BLACK)
        atop = attribution_br(c, cfg, CW - F['qr'], CH - 70, F['tag'], F['logo'])
        qx, qtop, qbot = F['qx'], F['qtop'], atop - 40
    else:
        c.role = 'panel'; rect(c, [0, SP, CW - 1, CH - 1], RED); c.role = 'rule'; rect(c, [0, SP - LINE // 2, CW - 1, SP + LINE // 2 - 1], BLACK)
        tx, ty, tw, th = name_tag(c, cfg, F['qx'], SP, F['tag'])
        c.role = 'logo'
        if opt == 'logotop': c.alpha_composite(lg, (tx, ty - LINE - 24 - lg.height)); qbot = CH - F['qbot']
        else: c.alpha_composite(lg, (CW - 70 - lg.width, CH - 70 - lg.height)); qbot = CH - F['qbot'] - 70
        qx, qtop = F['qx'], SP + F['qtop']
        c.role = 'qmark'; c.alpha_composite(qmark(F['qm'], BLACK), (qx - 8, qtop - round(F['qm'] * 0.82)))
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    f, ls = fit(words, 700, 75, CW - qx - F['qr'], qbot - qtop, F['q'], 1.06); lh = round(f.size * 1.06)
    if side:                                                         # 16:9: quote block (with its mark) centred in the panel
        qtop = qtop + (qbot - qtop - len(ls) * lh) // 2
        c.role = 'qmark'; c.alpha_composite(qmark(F['qm'], BLACK), (qx - 8, qtop - round(F['qm'] * 0.82)))
    draw_lines(c, ls, f, qx, qtop, lh, WHITE, hi, BLACK)
    c.meta = dict(side=side, split=SP, photo_box=(0, 0, PW, PH))
    return c

# ---- A3 ------------------------------------------------------------------------------------------------------------
# quote on top, the author below: the headshot on black, set into the red field so the red frames it like a border.
# The bordered name tag sits on the photo's top edge (its black border runs into the black); the logo sits inside the
# photo, bottom-right. box = the photo window (x0, y0, x1, y1); s = headshot scale; head = where the hair top lands
# below the box top. q = quote area (left, right margin, top, bottom); 16:9 puts the quote left, photo right.
A3_FMT = {
    '4x5':  dict(size=(1080, 1350), box=(60, 790, 1020, 1290), s=0.76, head=32, q=(75, 75, 175, 710), qm=170, qsize=84, tag=36, logo=64),
    '1x1':  dict(size=(1080, 1080), box=(50, 630, 1030, 1030), s=0.62, head=26, q=(70, 70, 140, 570), qm=140, qsize=74, tag=32, logo=54),
    '9x16': dict(size=(1080, 1920), box=(64, 1080, 940, 1500), s=0.62, head=26, q=(64, 140, 400, 1010), qm=170, qsize=88, tag=36, logo=60),
    '16x9': dict(size=(1920, 1080), box=(1180, 70, 1850, 1010), s=0.95, head=70, q=(90, 820, 150, 1000), qm=160, qsize=82, tag=36, logo=60),
}

def dark_fill(w, h, cx, cy, r):
    """near-black with a faint lift behind the head, so dark hair still separates from the background"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 8 + 34 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    return Image.fromarray(np.repeat(v[..., None], 3, 2).astype(np.uint8))

def A3(cfg, fmt='4x5'):
    F = A3_FMT[fmt]; CW, CH = F['size']; bx0, by0, bx1, by1 = F['box']; BW, BH = bx1 - bx0, by1 - by0
    c = Scene((CW, CH), RED); c.meta = dict(side=False)
    src = Image.open(headshot_path(cfg)).convert('RGB')
    S0 = tuple(int(v) for v in np.asarray(src)[5, 5])
    src = src.resize((round(src.width * F['s']), round(src.height * F['s'])), Image.LANCZOS)
    px = (BW - src.width) // 2; py = F['head'] - round(src.height * 0.07)      # hair top is ~7% down the headshot
    x0, y0 = min(0, px), min(0, py)
    fw, fh = max(BW, px + src.width) - x0, max(BH, py + src.height) - y0
    big = dark_fill(fw, fh, px - x0 + src.width * 0.53, py - y0 + src.height * 0.40, src.width * 0.35)
    ph = swap_backdrop(src, S0, big.crop((px - x0, py - y0, px - x0 + src.width, py - y0 + src.height)))
    big.paste(ph, (px - x0, py - y0))
    c.role = 'photo'; c.paste(big.crop((-x0, -y0, -x0 + BW, -y0 + BH)), (bx0, by0))
    name_tag(c, cfg, bx0 + round(F['tag'] * 0.9), by0, F['tag'], 'mid')
    lg = logo('Horizontal Logo, White TRANSPARENT.png', F['logo']); m = round(F['logo'] * 0.5)
    c.role = 'logo'; c.alpha_composite(lg, (bx1 - m - lg.width, by1 - m - lg.height))
    qx, qr, qt, qb = F['q']
    qw = (qr - qx) if fmt == '16x9' else (CW - qx - qr)
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    f, ls = fit(words, 700, 75, qw, qb - qt, F['qsize'], 1.06)
    lh = round(f.size * 1.06); y = qt + (qb - qt - len(ls) * lh) // 2
    c.role = 'qmark'; c.alpha_composite(qmark(F['qm'], BLACK), (qx - 8, y - round(F['qm'] * 0.82)))
    draw_lines(c, ls, f, qx, y, lh, WHITE, hi, BLACK)
    return c

# ---- B2 ------------------------------------------------------------------------------------------------------------
# the full red field; the quote is centred in qtop..qbot; logo above the bordered name tag, bottom-left (tagy = its bottom)
B2_FMT = {
    '4x5':  dict(size=(1080, 1350), x=75, r=75,  qm=240, qmy=50,  qtop=280, qbot=1050, q=110, tag=36, logo=70, tagy=1350 - 80),
    '1x1':  dict(size=(1080, 1080), x=70, r=70,  qm=190, qmy=35,  qtop=210, qbot=800,  q=96,  tag=32, logo=58, tagy=1080 - 65),
    '9x16': dict(size=(1080, 1920), x=64, r=140, qm=220, qmy=260, qtop=450, qbot=1260, q=104, tag=40, logo=80, tagy=1500),
    '16x9': dict(size=(1920, 1080), x=90, r=90,  qm=200, qmy=30,  qtop=200, qbot=830,  q=96,  tag=36, logo=64, tagy=1080 - 70),
}

def B2(cfg, fmt='4x5'):
    F = B2_FMT[fmt]; CW, CH = F['size']
    c = Scene((CW, CH), RED); c.meta = dict(side=False)
    c.role = 'qmark'; c.alpha_composite(qmark(F['qm'], BLACK), (F['x'] - 12, F['qmy']))
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    qh = F['qbot'] - F['qtop']
    f, ls = fit(words, 800, 75, CW - F['x'] - F['r'], qh, F['q'], 1.02)
    lh = round(f.size * 1.02); y0 = F['qtop'] + (qh - len(ls) * lh) // 2
    draw_lines(c, ls, f, F['x'], y0, lh, BLACK, hi, WHITE)
    if fmt == '16x9': attribution_br(c, cfg, CW - F['r'], F['tagy'], F['tag'], F['logo'], photo=True); return c
    byline(c, cfg, F['x'], F['tagy'], F['tag'], F['logo'], 'left', photo=True)
    return c

FORMATS = ['4x5', '1x1', '9x16', '16x9']

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    fmts = cfg.get('formats', FORMATS)
    if '--formats' in sys.argv: fmts = sys.argv[sys.argv.index('--formats') + 1].split(',')
    out = os.path.join(base, cfg.get('out', 'card'))
    for L in cfg.get('layouts', ['A2-poster+logotop', 'B2']):
        for fm in fmts:
            name = L.split('-')[0]
            im = (A2(cfg, L.split('-', 1)[1], fm) if name == 'A2' else A3(cfg, fm) if name == 'A3' else B2(cfg, fm)).flatten()
            im.convert('RGB').save(f'{out}_{name}_{fm}.png'); print('wrote', f'{out}_{name}_{fm}.png')
