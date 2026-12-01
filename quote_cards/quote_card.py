"""Pull-quote share cards (static, 4:5 1080x1350 for now).
  A2 = author spotlight: author cut-out over a dark backdrop on top, red quote panel below
  B2 = quote center stage: full red field, the same type treatment
Usage: python3 quote_card.py <card.json>   (writes next to the json)
card.json: {"quote": "...", "highlight": "phrase within the quote", "author": "NAME", "headshot": "slug or path",
            "layouts": ["A2a", "A2b", "B2"], "out": "prefix"}"""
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

def tokens(quote, highlight):
    q = quote.replace(' . . .', ' . . .').replace('. . . ', '. . . ')
    words = q.split(' ')
    hw = highlight.replace(' . . .', ' . . .').split(' ') if highlight else []
    hi = set()
    for i in range(len(words) - len(hw) + 1):
        if hw and [w.strip('.,;:!?“”"') for w in words[i:i + len(hw)]] == [w.strip('.,;:!?“”"') for w in hw]:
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
    sp = text_len(' ', f)
    for li, ln in enumerate(lines):
        cx = x
        for i, w in ln:
            c.alpha_composite(text_img(w, f, hicol if i in hi else col), (round(cx), round(y + li * lh)))
            cx += text_len(w, f) + sp

def qmark(size, col): return text_img('“', font(800, 75, size), col)

def tag(txt, f, fg, bg, padx=16, pady=6):
    t = text_img(txt, f, fg); b = Image.new('RGBA', (t.width + 2 * padx, round(f.size * 1.25)), bg)
    b.alpha_composite(t, (padx, round(f.size * 0.08))); return b

def cutout(cfg):
    hs = cfg['headshot']
    p = hs if os.path.exists(hs) else os.path.join(HERE, 'cutouts', hs + '.png')
    return Image.open(p).convert('RGBA')

def backdrop(h, cx, cy, r):
    """near-black with a soft lift behind the head, so dark hair separates from the background"""
    yy, xx = np.mgrid[0:h, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    v = 10 + 42 * g
    return Image.fromarray(np.dstack([v, v, v, np.full_like(v, 255)]).astype(np.uint8), 'RGBA')

def quote_block(c, cfg, x, y, width, max_h, start, hicol, col=WHITE):
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    f, ls = fit(words, 700, 75, width, max_h, start, 1.06)
    lh = round(f.size * 1.06)
    draw_lines(c, ls, f, x, y, lh, col, hi, hicol)
    return y + len(ls) * lh

def headshot_path(cfg):
    hs = cfg['headshot']
    return hs if os.path.exists(hs) else os.path.join(ROOT, 'headshots', hs + '.jpg')

def recolor(im, src_bg, dst_bg):
    """The headshots are a grey subject on a flat colour; every pixel is a mix of the two (soft hair edges included),
    so moving the colour component from src_bg to dst_bg swaps the backdrop with no cut-out."""
    a = np.asarray(im.convert('RGB')).astype(np.float32); S = np.float32(src_bg); D = np.float32(dst_bg)
    k = np.clip((a.max(2) - a.min(2)) / (S.max() - S.min()), 0, 1)[..., None]
    return Image.fromarray(np.clip(a + k * (D - S), 0, 255).astype(np.uint8))

BG_HUES = {'red': RED, 'deep': (150, 0, 28)}
TEXTURES = {'poster': os.path.join(HERE, 'textures', 'red-poster-wall.jpg')}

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

def A2(cfg, variant):
    """variant: '<backdrop>' or '<backdrop>+logotop'  (backdrop: red, deep, poster)"""
    kind, _, opt = variant.partition('+')
    c = Image.new('RGBA', (W, H), BLACK)
    PT = 560
    src = Image.open(headshot_path(cfg)).convert('RGB')
    S0 = tuple(int(v) for v in np.asarray(src)[5, 5])               # the studio backdrop colour (top-left corner)
    s = 0.70; src = src.resize((round(src.width * s), round(src.height * s)), Image.LANCZOS)
    x0 = (W - src.width) // 2
    big = backdrop_fill(kind, W, max(PT, src.height))              # one backdrop for the segment and the photo
    bg = big.crop((0, 0, W, PT))
    ph = swap_backdrop(src, S0, big.crop((x0, 0, x0 + src.width, src.height)))
    c.paste(bg, (0, 0)); c.paste(ph, (x0, 0))
    d = ImageDraw.Draw(c)
    d.rectangle([0, PT, W, H], fill=RED)
    d.rectangle([0, PT - LINE // 2, W, PT + LINE // 2], fill=BLACK)            # the rule between photo and quote
    fT = font(800, 80, 36); t = text_img(cfg['author'], fT, RED)
    tw, th = t.width + 32, round(fT.size * 1.25); tx, ty = 70, PT - th // 2
    d.rectangle([tx - LINE, ty - LINE, tx + tw + LINE - 1, ty + th + LINE - 1], fill=BLACK)   # border joins the rule
    d.rectangle([tx, ty, tx + tw - 1, ty + th - 1], fill=WHITE)
    c.alpha_composite(t, (tx + 16, ty + round(fT.size * 0.08)))
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 70)
    if opt == 'logotop':
        c.alpha_composite(lg, (tx, ty - LINE - 26 - lg.height))
        bottom = H - 80
    else:
        c.alpha_composite(lg, (W - 70 - lg.width, H - 70 - lg.height)); bottom = H - 150
    c.alpha_composite(qmark(170, BLACK), (62, PT + 40))
    quote_block(c, cfg, 70, PT + 160, W - 140, bottom - (PT + 160) - 10, 84, BLACK)
    return c

def B2(cfg):
    c = Image.new('RGBA', (W, H), RED)
    c.alpha_composite(qmark(260, BLACK), (60, 40))
    words, hi = tokens(cfg['quote'], cfg.get('highlight'))
    f, ls = fit(words, 800, 75, W - 150, 780, 110, 1.02)
    lh = round(f.size * 1.02); y0 = 300 + (780 - len(ls) * lh) // 2
    draw_lines(c, ls, f, 75, y0, lh, BLACK, hi, WHITE)
    ImageDraw.Draw(c).rectangle([75, H - 150, 135, H - 144], fill=BLACK)
    c.alpha_composite(text_img(cfg['author'], font(800, 80, 36), BLACK), (75, H - 120))
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 70); c.alpha_composite(lg, (W - 75 - lg.width, H - 75 - lg.height))
    return c

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    out = os.path.join(base, cfg.get('out', 'card'))
    for L in cfg.get('layouts', ['A2a', 'A2b', 'B2']):
        im = A2(cfg, L.split('-', 1)[1]) if L.startswith('A2') else B2(cfg)
        im.convert('RGB').save(f'{out}_{L}_4x5.png'); print('wrote', f'{out}_{L}_4x5.png')
