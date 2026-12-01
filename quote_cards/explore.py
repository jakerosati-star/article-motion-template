"""Pull-quote share card explorations (static frames, 1080x1350 / 4:5). Six directions:
A = author spotlight (A1 Columnist, A2 Split, A3 Portrait cut-out)
B = quote center stage (B1 Big Type, B2 Red Field, B3 Highlighter)
Run from quote_cards/. Writes explore/*.png and explore/contact_sheet.png"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from render_card import font, text_img, text_len

W, H = 1080, 1350
RED = (228, 0, 43); WHITE = (255, 255, 255); BLACK = (0, 0, 0); CREAM = (240, 236, 226); INK = (18, 18, 18)
QUOTE = "Trump and the post-liberals don’t want isolation. They want to work with China and Russia against the free world."
HI = {"China", "and", "Russia", "against", "the", "free", "world."}       # highlighted run (from 'China' on)
HI_FROM = QUOTE.split().index("China")
AUTHOR = "JONATHAN V. LAST"; ROLE = "EDITOR"; HEADSHOT = os.path.join(ROOT, 'headshots', 'jonathan-v-last.jpg')
LOGO = os.path.join(ROOT, 'BW Logos (transparent)')

def logo(name, h):
    im = Image.open(os.path.join(LOGO, name)).convert('RGBA'); bb = im.getbbox(); im = im.crop(bb)
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)

def wrap(words, f, width):
    lines, cur = [], []
    for i, w in enumerate(words):
        test = ' '.join(x for _, x in cur + [(i, w)])
        if cur and text_len(test, f) > width: lines.append(cur); cur = [(i, w)]
        else: cur.append((i, w))
    if cur: lines.append(cur)
    return lines

def fit(words, wt, wd, width, max_h, start, lh_k=1.0, min_size=30):
    s = start
    while s > min_size:
        f = font(wt, wd, s); ls = wrap(words, f, width)
        if len(ls) * s * lh_k <= max_h: return f, ls
        s -= 2
    f = font(wt, wd, s); return f, wrap(words, f, width)

def draw_lines(canvas, lines, f, x, y, lh, col, hicol=None, hibg=None, align='left', width=None, pad=0.12):
    """per-word colour (words from HI_FROM on get hicol), optional highlighter bar behind them"""
    sp = text_len(' ', f)
    for li, ln in enumerate(lines):
        lw = text_len(' '.join(w for _, w in ln), f)
        cx = x + ((width - lw) / 2 if align == 'center' else 0)
        yy = y + li * lh
        if hibg:
            hs = [(text_len(' '.join(w for _, w in ln[:k]) + (' ' if k else ''), f), text_len(w, f)) for k, (i, w) in enumerate(ln) if i >= HI_FROM]
            if hs:
                x0 = cx + hs[0][0] - f.size * pad; x1 = cx + hs[-1][0] + hs[-1][1] + f.size * pad
                ImageDraw.Draw(canvas).rectangle([x0, yy + f.size * 0.10, x1, yy + f.size * 1.02], fill=hibg)
        for k, (i, w) in enumerate(ln):
            c = hicol if (hicol and i >= HI_FROM) else col
            im = text_img(w, f, c); canvas.alpha_composite(im, (round(cx), round(yy)))
            cx += text_len(w, f) + sp

def headshot(size, circle=False, ring=None):
    im = Image.open(HEADSHOT).convert('L').resize((size, size), Image.LANCZOS).convert('RGBA')
    if circle:
        S = 4; m = Image.new('L', (size * S, size * S), 0); ImageDraw.Draw(m).ellipse([0, 0, size * S - 1, size * S - 1], fill=255)
        im.putalpha(m.resize((size, size), Image.LANCZOS))
    if ring:
        out = Image.new('RGBA', (size + 2 * ring[1], size + 2 * ring[1]), (0, 0, 0, 0))
        S = 4; m = Image.new('L', (out.width * S, out.height * S), 0); ImageDraw.Draw(m).ellipse([0, 0, out.width * S - 1, out.height * S - 1], fill=255)
        rc = Image.new('RGBA', out.size, ring[0]); rc.putalpha(m.resize(out.size, Image.LANCZOS)); out.alpha_composite(rc)
        out.alpha_composite(im, (ring[1], ring[1])); return out
    return im

def qmark(size, col):                                      # an oversized opening quote mark
    return text_img('“', font(800, 75, size), col)

def tag(txt, f, fg, bg, padx=12, pady=6):
    t = text_img(txt, f, fg); b = Image.new('RGBA', (t.width + 2 * padx, round(f.size * 1.25)), bg)
    b.alpha_composite(t, (padx, round(f.size * 0.08))); return b

words = QUOTE.split()

# ---------- A1 Columnist: circular portrait + name block up top, quote below ------------------------------------
def A1():
    c = Image.new('RGBA', (W, H), BLACK)
    hs = headshot(250, circle=True, ring=(RED, 8)); c.alpha_composite(hs, (80, 90))
    fN = font(800, 80, 50); fR = font(600, 100, 24)
    c.alpha_composite(text_img(AUTHOR, fN, WHITE), (370, 160)); c.alpha_composite(text_img(ROLE + ', THE BULWARK', fR, RED), (372, 228))
    ImageDraw.Draw(c).rectangle([80, 410, 200, 418], fill=RED)
    f, ls = fit(words, 700, 75, W - 160, 680, 120)
    lh = round(f.size * 1.04); y0 = 470 + (680 - len(ls) * lh) // 2
    draw_lines(c, ls, f, 80, y0, lh, WHITE, hicol=RED)
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 44); lg.putalpha(lg.getchannel('A').point(lambda v: v * 0.7)); c.alpha_composite(lg, (80, H - 120))
    return c

# ---------- A2 Split: big portrait top, red quote panel bottom -----------------------------------------------------
def A2():
    c = Image.new('RGBA', (W, H), BLACK)
    ph = Image.open(HEADSHOT).convert('L').resize((W, W), Image.LANCZOS).convert('RGBA'); c.alpha_composite(ph.crop((0, 60, W, 660)), (0, 0))
    ImageDraw.Draw(c).rectangle([0, 600, W, H], fill=RED)
    c.alpha_composite(tag(AUTHOR, font(800, 80, 34), RED, WHITE, 16, 6), (70, 572))
    qm = qmark(200, BLACK); c.alpha_composite(qm, (60, 620))
    f, ls = fit(words, 700, 75, W - 140, 470, 100)
    draw_lines(c, ls, f, 70, 760, round(f.size * 1.04), WHITE, hicol=BLACK)
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 40); c.alpha_composite(lg, (W - 70 - lg.width, H - 100))
    return c

# ---------- A3 Portrait cut-out: big author on black, quote overlapping, red quote mark --------------------------------
def A3():
    c = Image.new('RGBA', (W, H), BLACK)
    S_ = 760
    ph = Image.open(HEADSHOT).convert('L').resize((S_, S_), Image.LANCZOS)
    ph = Image.fromarray((np.array(ph) * 0.9).astype(np.uint8)).convert('RGBA')
    fade = np.ones((S_, S_), np.float32); fade[:, :240] *= np.linspace(0, 1, 240)[None, :]   # melts into the black
    fade[:160, :] *= np.linspace(0, 1, 160)[:, None]
    ph.putalpha(Image.fromarray((fade * 255).astype(np.uint8))); c.alpha_composite(ph, (W - S_ + 60, H - S_))
    c.alpha_composite(qmark(220, RED), (60, 30))
    f, ls = fit(words, 700, 75, W - 150, 420, 84)
    lh = round(f.size * 1.04); draw_lines(c, ls, f, 75, 210, lh, WHITE, hicol=RED)
    yb = 210 + len(ls) * lh + 40
    ImageDraw.Draw(c).rectangle([75, yb, 135, yb + 6], fill=RED)
    c.alpha_composite(text_img(AUTHOR, font(800, 80, 40), WHITE), (75, yb + 30))
    lg = logo('Horizontal Logo, White TRANSPARENT.png', 40); lg.putalpha(lg.getchannel('A').point(lambda v: v * 0.7)); c.alpha_composite(lg, (75, H - 110))
    return c

# ---------- B1 Big Type: black, giant red quote mark, quote fills the frame ---------------------------------------------
def B1():
    c = Image.new('RGBA', (W, H), BLACK)
    c.alpha_composite(qmark(420, RED), (40, -40))
    f, ls = fit(words, 800, 75, W - 150, 800, 120)
    draw_lines(c, ls, f, 75, 300, round(f.size * 1.0), WHITE, hicol=RED)
    hs = headshot(64, circle=True); c.alpha_composite(hs, (75, H - 150))
    c.alpha_composite(text_img(AUTHOR, font(700, 90, 26), WHITE), (155, H - 132))
    lg = logo('Ship Icon Logo, Red TRANSPARENT.png', 64); c.alpha_composite(lg, (W - 75 - lg.width, H - 150))
    return c

# ---------- B2 Red Field: full red, black type, white underline -------------------------------------------------------
def B2():
    c = Image.new('RGBA', (W, H), RED)
    c.alpha_composite(tag('THE BULWARK', font(700, 75, 32), RED, BLACK, 14, 6), (75, 90))
    f, ls = fit(words, 800, 75, W - 150, 900, 112)
    lh = round(f.size * 1.0); y0 = (H - len(ls) * lh) // 2 - 10
    draw_lines(c, ls, f, 75, y0, lh, BLACK, hicol=WHITE)
    c.alpha_composite(text_img('— ' + AUTHOR, font(700, 90, 30), BLACK), (75, H - 140))
    lg = logo('Ship Icon Logo, Black TRANSPARENT.png', 60); c.alpha_composite(lg, (W - 75 - lg.width, H - 150))
    return c

# ---------- B3 Highlighter: cream paper, black type, red marker behind the key phrase, centered ----------------------
def B3():
    c = Image.new('RGBA', (W, H), CREAM)
    g = np.random.default_rng(1).normal(0, 5, (H, W)); a = np.array(c).astype(np.float32); a[..., :3] += g[..., None]
    c = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    f, ls = fit(words, 800, 75, W - 170, 820, 104)
    lh = round(f.size * 1.08); y0 = (H - len(ls) * lh) // 2 - 30
    q = qmark(220, RED); c.alpha_composite(q, ((W - q.width) // 2, y0 - 210))
    draw_lines(c, ls, f, 85, y0, lh, INK, hicol=WHITE, hibg=RED, align='center', width=W - 170)
    by = text_img(AUTHOR, font(700, 90, 28), INK); hs = headshot(56, circle=True)
    tw = hs.width + 16 + by.width; x = (W - tw) // 2
    c.alpha_composite(hs, (x, H - 170)); c.alpha_composite(by, (x + hs.width + 16, H - 154))
    lg = logo('Horizontal Logo, Black and Red TRANSPARENT.png', 34); c.alpha_composite(lg, ((W - lg.width) // 2, H - 80))
    return c

if __name__ == '__main__':
    out = os.path.join(HERE, 'explore'); os.makedirs(out, exist_ok=True)
    ims = {}
    for fn in (A1, A2, A3, B1, B2, B3):
        im = fn().convert('RGB'); im.save(os.path.join(out, f'{fn.__name__}.png')); ims[fn.__name__] = im
    # contact sheet: two rows of three, labelled
    tw, th, gap = 432, 540, 30
    sheet = Image.new('RGB', (3 * tw + 4 * gap, 2 * (th + 60) + 2 * gap), (40, 40, 40))
    names = {'A1': 'A1  Columnist', 'A2': 'A2  Split', 'A3': 'A3  Portrait', 'B1': 'B1  Big Type', 'B2': 'B2  Red Field', 'B3': 'B3  Highlighter'}
    for i, k in enumerate(names):
        r, col = divmod(i, 3); x = gap + col * (tw + gap); y = gap + r * (th + 60 + gap)
        sheet.paste(ims[k].resize((tw, th), Image.LANCZOS), (x, y + 50))
        lab = text_img(names[k], font(700, 90, 30), (230, 230, 230)); sheet.paste(lab, (x, y + 6), lab)
    sheet.save(os.path.join(out, 'contact_sheet.png'))
