"""Five alternative still directions for the Bulwark+ promo card (no author), 4:5, for review.
Same copy in all five; brand type (Special Gothic), brand colours, brand logos. The bottom 170px stay empty (4:5 link bar).
Usage: python3 explore_promo.py <card.json>   -> <out>_X1..X5_4x5.png + a contact sheet, in <card dir>/explore/"""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import quote_card as Q
from quote_card import font, text_img, text_len, tokens, wrap, RED, WHITE, BLACK
from collage import paper, shadow, PAPER, INK, ATTR_WD

W, H = 1080, 1350; LINK = 170
NEON = (0xFF, 0xF2, 0x00)                 # the appeal highlight (article cards)
DARK = (17, 17, 17)

def bg(kind): return Q.backdrop_fill(kind, W, H).convert('RGBA')
def flat(col):
    a = np.zeros((H, W, 3), np.float32) + np.float32(col) + np.random.default_rng(1).normal(0, 2.2, (H, W, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert('RGBA')
def logo(name, h): return Q.logo(name, h)
def ink_bbox(im): return im.getchannel('A').getbbox()

def put(c, im, x, y_ink_top):
    """place so the ink (not the line box) starts at y; returns the ink bottom"""
    bb = ink_bbox(im); c.alpha_composite(im, (round(x), round(y_ink_top - bb[1]))); return y_ink_top + bb[3] - bb[1]

def tag(txt, size, bgc, fg=WHITE):
    t = text_img(txt, font(800, 75, size), fg); b = ink_bbox(t); px, py = round(size * .42), round(size * .3)
    box = Image.new('RGBA', (b[2] - b[0] + 2 * px, b[3] - b[1] + 2 * py), tuple(bgc) + (255,))
    box.alpha_composite(t, (px - b[0], py - b[1])); return box

def fit_lines(words, wt, wd, width, start, max_lines=3, hi=()):
    """the largest size that fits; the highlight starts its own line, so the offer is never split from its lead-in"""
    cut = min(hi) if hi else 0
    for sz in range(start, 30, -2):
        f = font(wt, wd, sz)
        ls = (wrap(words[:cut], f, width) if cut else []) + [[(i + cut, w) for i, w in l] for l in wrap(words[cut:], f, width)]
        if len(ls) <= max_lines and not (len(ls) > 1 and len(ls[-1]) == 1): return f, ls
    return f, ls

def headline(c, cfg, x, y, width, start, col, hi_mode, hi_col, lhk=1.12, wt=800, wd=75, max_lines=3):
    """the headline; the highlight as 'marker' (flat box behind, appeal style), 'text' (colour only) or 'paper' (torn
    patch). Returns the ink bottom."""
    words, hi = tokens(cfg['headline'], cfg.get('highlight'))
    f, ls = fit_lines(words, wt, wd, width - round(start * .3), start, max_lines, hi)
    lh = round(f.size * lhk); sp = text_len(' ', f)
    asc = ink_bbox(text_img('Hx', f, WHITE))
    top = y - asc[1]; bottom = y
    for li, ln in enumerate(ls):
        cx = x; ly = top + li * lh
        run = [(i, w) for i, w in ln if i in hi]
        if run and hi_mode in ('marker', 'paper'):
            x0 = x + sum(text_len(w, f) + sp for i, w in ln[:ln.index(run[0])])
            x1 = x0 + text_len(' '.join(w for _, w in run), f)
            px, py = round(f.size * .12), round(f.size * .06)
            if hi_mode == 'marker':
                d = ImageDraw.Draw(c); y0_ = ly + asc[1] - py; y1_ = ly + asc[3] + py + round(f.size * .08)
                d.polygon([(x0 - px, y0_ + 4), (x1 + px, y0_), (x1 + px - 4, y1_), (x0 - px + 2, y1_ + 3)], fill=hi_col)
            else:
                p, _ = paper(round(x1 - x0) + 2 * px, asc[3] - asc[1] + 2 * py + round(f.size * .1), PAPER, rough=4, seed=li)
                c.alpha_composite(p, (round(x0 - px - (p.width - (x1 - x0 + 2 * px)) / 2), round(ly + asc[1] - py - (p.height - (asc[3] - asc[1] + 2 * py + f.size * .1)) / 2)))
        for i, w in ln:
            col_ = col
            if i in hi: col_ = BLACK if hi_mode == 'marker' else (hi_col if hi_mode == 'text' else RED)
            c.alpha_composite(text_img(w, f, col_), (round(cx), round(ly))); cx += text_len(w, f) + sp
        bottom = ly + asc[3]
    return bottom, f

def sub(c, cfg, x, y, size, col, width, wt=700, wd=75):
    f = font(wt, wd, size); y_ = y
    for row in wrap(cfg['sub'].split(' '), f, width):
        y_ = put(c, text_img(' '.join(w for _, w in row), f, col), x, y_) + round(size * .32)
    return y_

# ---- X1: appeal black. The article-card appeal look: black, red tag, neon-yellow marker on the offer -------------
def X1(cfg):
    c = bg('bg-black'); x = 80
    t = tag(cfg['tag'], 38, RED); lg = logo('Horizontal Logo, White TRANSPARENT.png', 62)
    y = 330; c.alpha_composite(t, (x, y)); c.alpha_composite(lg, (W - 80 - lg.width, y + (t.height - lg.height) // 2))
    b, f = headline(c, cfg, x, y + t.height + 70, W - 160, 176, WHITE, 'marker', NEON)
    sub(c, cfg, x, b + 64, 58, WHITE, W - 160)
    return c

# ---- X2: the big number. Brand red, a huge "30" carries the offer; the line under it says what it is -----------
def X2(cfg):
    c = bg('bg-red'); x = 80
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 62); c.alpha_composite(lg, (x, 90))
    t = tag(cfg['tag'], 34, BLACK); c.alpha_composite(t, (W - 80 - t.width, 90 + (lg.height - t.height) // 2))
    n = text_img('30', font(800, 75, 700), WHITE); y = put(c, n, x - 18, 250)
    y = put(c, text_img('DAYS FREE', font(800, ATTR_WD, 118), WHITE), x, y + 40)
    y = put(c, text_img('of Bulwark+', font(800, 75, 120), BLACK), x, y + 44)
    c.alpha_composite(Image.new('RGBA', (W - 160, 6), WHITE + (255,)), (x, y + 60))
    sub(c, cfg, x, y + 106, 52, WHITE, W - 160)
    return c

# ---- X3: split. The article card's layout with the brand as the art: red panel with the stacked logo, red rule,
# black copy panel -------------------------------------------------------------------------------------------------
def X3(cfg):
    c = bg('bg-black'); split = 560
    top = bg('bg-red').crop((0, 0, W, split)); c.alpha_composite(top, (0, 0))
    lg = logo('Stacked Logo, White TRANSPARENT.png', 330); c.alpha_composite(lg, ((W - lg.width) // 2, (split - lg.height) // 2))
    c.alpha_composite(Image.new('RGBA', (W, 8), RED + (255,)), (0, split))
    x = 80; t = tag(cfg['tag'], 34, RED); c.alpha_composite(t, (x, split + 64))
    b, f = headline(c, cfg, x, split + 64 + t.height + 44, W - 160, 128, WHITE, 'marker', NEON)
    sub(c, cfg, x, b + 40, 44, WHITE, W - 160)
    return c

# ---- X4: the paper sheet. One clean torn sheet on the dark red, the offer set on it in ink, the highlight red ---
def X4(cfg):
    c = bg('bg-red'); sw, sh_ = 920, 900; sx, sy = (W - sw) // 2, 130
    p, pad = paper(sw, sh_, PAPER, rough=4, seed=8); p, b_ = shadow(p, blur=14, off=(0, 10), alpha=0.35)
    c.alpha_composite(p, (sx - pad - b_, sy - pad - b_))
    x = sx + 70; lg = logo('Horizontal Logo, Black and Red TRANSPARENT.png', 66); c.alpha_composite(lg, (x, sy + 70))
    b, f = headline(c, cfg, x, sy + 230, sw - 140, 168, INK, 'text', RED)
    c.alpha_composite(Image.new('RGBA', (120, 8), RED + (255,)), (x, b + 54))
    sub(c, cfg, x, b + 110, 54, INK, sw - 140)
    t = tag(cfg['tag'], 34, RED); c.alpha_composite(t, (x, sy + sh_ - 70 - t.height))
    return c

# ---- X5: light. Off-white page, ink type, the offer in red, the black-and-red wordmark ---------------------------
def X5(cfg):
    c = flat((244, 241, 234)); x = 80
    c.alpha_composite(Image.new('RGBA', (W, 18), RED + (255,)), (0, 0))
    lg = logo('Horizontal Logo, Black and Red TRANSPARENT.png', 64); c.alpha_composite(lg, (x, 110))
    t = tag(cfg['tag'], 36, RED); y = 380; c.alpha_composite(t, (x, y))
    b, f = headline(c, cfg, x, y + t.height + 56, W - 160, 160, DARK, 'text', RED, lhk=1.04)
    sub(c, cfg, x, b + 60, 54, DARK, W - 160)
    return c

if __name__ == '__main__':
    path = sys.argv[1]; cfg = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
    od = os.path.join(base, 'explore'); os.makedirs(od, exist_ok=True); out = cfg.get('out', 'promo'); ims = []
    for fn in (X1, X2, X3, X4, X5):
        im = fn(cfg).convert('RGB'); p = os.path.join(od, f'{out}_{fn.__name__}_4x5.png'); im.save(p); ims.append(im); print('wrote', p)
    g = 40; sheet = Image.new('RGB', (5 * 540 + 6 * g, 675 + 2 * g + 50), (235, 235, 235)); d = ImageDraw.Draw(sheet)
    for k, im in enumerate(ims):
        sheet.paste(im.resize((540, 675), Image.LANCZOS), (g + k * (540 + g), g + 50))
        d.text((g + k * (540 + g), g), f'X{k + 1}', fill=(0, 0, 0), font=font(800, 75, 40))
    sheet.save(os.path.join(od, f'{out}_alternatives.png')); print('wrote sheet')
