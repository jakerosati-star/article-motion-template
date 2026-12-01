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

def A2(cfg, variant):
    c = Image.new('RGBA', (W, H), BLACK)
    PT = 560
    bgc = BG_HUES[variant]
    src = Image.open(headshot_path(cfg)).convert('RGB')
    S0 = tuple(int(v) for v in np.asarray(src)[5, 5])              # the studio backdrop colour (top-left corner)
    ph = recolor(src, S0, bgc)
    s = 0.70; ph = ph.resize((round(ph.width * s), round(ph.height * s)), Image.LANCZOS)
    ImageDraw.Draw(c).rectangle([0, 0, W, PT], fill=bgc)            # the backdrop continues out to the card edges
    c.paste(ph, ((W - ph.width) // 2, 0))
    ImageDraw.Draw(c).rectangle([0, PT, W, H], fill=RED)
    if variant == 'red': ImageDraw.Draw(c).rectangle([0, PT, W, PT + 6], fill=BLACK)   # a rule separates photo from panel
    t = tag(cfg['author'], font(800, 80, 36), RED, WHITE); c.alpha_composite(t, (70, PT - t.height // 2))
    c.alpha_composite(qmark(170, BLACK), (62, PT + 40))
    quote_block(c, cfg, 70, PT + 160, W - 140, H - 150 - (PT + 160) - 10, 80, BLACK)
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 70); c.alpha_composite(lg, (W - 70 - lg.width, H - 70 - lg.height))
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
        im = A2(cfg, L.split('-')[1]) if L.startswith('A2') else B2(cfg)
        im.convert('RGB').save(f'{out}_{L}_4x5.png'); print('wrote', f'{out}_{L}_4x5.png')
