"""EOY campaign motion drafts.

python3 build/eoy_anim.py v7 A 4x5        -> out/v7_A_4x5.mp4
treatments: A (strips slap in), B (strips rip open), C (A + photocopy flicker), T (type-only)

Every layer is lifted from the designer's flat export (exact type, tape, logo) and the
face strips are rebuilt from the uncropped photos (registered + graded to match), so the
final frame of the animation is the approved static ad.
"""
import os, sys, subprocess, math
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layers as L

FPS = 30
DUR = 8.0
OUT = os.path.join(L.ROOT, 'out')
SIZES = {'1x1': (1080, 1080), '4x5': (1080, 1350), '9x16': (1080, 1920)}


# ---------------------------------------------------------------- easing
def clamp01(x): return max(0.0, min(1.0, x))
def ease_out_cubic(x): x = clamp01(x); return 1 - (1 - x) ** 3
def ease_out_back(x, s=1.7):
    x = clamp01(x); x -= 1; return 1 + (s + 1) * x ** 3 + s * x ** 2
def ease_in_out(x): x = clamp01(x); return x * x * (3 - 2 * x)


def affine_about(cx, cy, scale=1.0, rot_deg=0.0, dx=0.0, dy=0.0):
    a = math.radians(rot_deg); c, s = math.cos(a) * scale, math.sin(a) * scale
    return np.float32([[c, -s, cx - c * cx + s * cy + dx], [s, c, cy - s * cx - c * cy + dy]])


def warp_layer(rgba, M, W, H):
    return cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def over(dst, rgba):
    a = rgba[..., 3:4]
    dst *= (1 - a); dst += rgba[..., :3] * a
    return dst


# ---------------------------------------------------------------- tape entrance
# Matches the Bulwark Daily intro: a stop-motion sticker. It arrives as its see-through, mirrored
# back side, flips face-up with its far end still folded back (mirrored flap, tilted), the flap
# unfolds, and it snaps flat in a couple of jittery steps. Animated "on twos" (15 steps/s).
STEP = 1 / 15.
TAPE_DUR = 0.53
def q(t): return math.floor(t / STEP + 1e-6) * STEP


def backside(rgba, cx, W, H, alpha=0.5, whiten=0.45):
    m = warp_layer(rgba, np.float32([[-1, 0, 2 * cx], [0, 1, 0]]), W, H)
    m[..., :3] = m[..., :3] * (1 - whiten) + 235 * whiten
    m[..., 3] *= alpha
    return m


def draw_tape(img, el, dt, W, H):
    if dt < 0: return img
    t = q(dt)
    rgba = el['rgba']; x0, x1, cy = el['x0'], el['x1'], el['cy']; w = x1 - x0; cx = (x0 + x1) / 2
    xs = np.arange(W)[None]
    if t < 0.14:                      # back side, drifting in from lower-left
        k = t / 0.14
        layer = backside(rgba, cx, W, H, 0.42 + 0.2 * k)
        M = affine_about(cx, cy, 1.05, -7 + 3 * k, -46 * (1 - k) - 10, 30 * (1 - k) + 8)
        return over(img, warp_layer(layer, M, W, H))
    if t < 0.36:                      # face-up, end folded back and lifting flat
        k = (t - 0.14) / 0.22
        xf = x0 + w * (0.58 + 0.42 * k)
        rot = -3.0 * (1 - k) - 0.8
        front = rgba.copy(); front[..., 3] *= (xs < xf)
        seg = rgba.copy(); seg[..., 3] *= (xs >= xf)
        flap = backside(seg, (xf + x1) / 2, W, H, 0.9, 0.35)
        Mt = affine_about(cx, cy, 1.02 - 0.02 * k, rot, -6 * (1 - k), 4 * (1 - k))
        img = over(img, warp_layer(front, Mt, W, H))
        if xf < x1 - 2:
            Mf = affine_about(xf, cy, 1.0, 16 * (1 - k) + 3, 0, -6 * (1 - k))
            Mf = (np.vstack([Mt, [0, 0, 1]]) @ np.vstack([Mf, [0, 0, 1]]))[:2]
            img = over(img, warp_layer(flap, Mf, W, H))
        return img
    if t < TAPE_DUR:                  # snap flat: two little jolts
        j = [(1.2, -2, 1), (-0.5, 1, 0), (0.2, 0, 0)][min(2, int((t - 0.36) / STEP))]
        return over(img, warp_layer(rgba, affine_about(cx, cy, 1.0, j[0], j[1], j[2]), W, H))
    return over(img, rgba)


def letter_cuts(alpha):
    """x positions splitting a line of type into letters (gaps in column coverage)."""
    col = alpha.max(0) > 0.12
    xs = np.nonzero(col)[0]
    if not len(xs): return [], 0, 0
    cuts = []
    lab, n = ndi.label(col)
    for k in range(1, n + 1):
        c = np.nonzero(lab == k)[0]; cuts.append(c.max() + 1)
    return cuts, xs.min(), xs.max() + 1


LETTERS_PER_SEC = 42
def draw_text(img, el, dt, W, H):
    if dt < 0: return img
    t = q(dt)
    cuts = el['cuts']
    n = int(t * LETTERS_PER_SEC) + 1
    if n >= len(cuts): return over(img, el['rgba'])
    xe = cuts[n - 1]
    rgba = el['rgba'].copy(); rgba[..., 3] *= (np.arange(W)[None] < xe)
    return over(img, rgba)


# ---------------------------------------------------------------- layer prep
def white_lines(white, min_gap=10):
    rows = white.max(1) > 0.3
    lab, n = ndi.label(ndi.binary_closing(rows, iterations=min_gap // 2))
    out = []
    for k in range(1, n + 1):
        r = np.nonzero(lab == k)[0]
        y0, y1 = max(0, r.min() - 3), min(white.shape[0], r.max() + 4)
        a = np.zeros_like(white); a[y0:y1] = white[y0:y1]
        xs = np.nonzero(a.max(0) > 0.3)[0]
        out.append({'alpha': a, 'box': (y0, y1, xs.min(), xs.max() + 1)})
    return out


def build_layers(version, size, photo):
    flat = os.path.join(L.ROOT, 'source', f'{version}_{size}.jpg')
    o = L.extract(flat, photo)
    f = o['flat']; H, W = o['H'], o['W']
    lay = {'W': W, 'H': H, 'flat': f, 'o': o}
    # tapes: flat pixels inside tape mask, white text knocked out + inpainted (text animates separately)
    tapes = []
    white_left = o['white'].copy()
    for kind, regs in (('red', o['red_tape']), ('yellow', o['yel_tape'])):
        for j, r in enumerate(regs):
            m = ndi.binary_dilation(r['mask'], iterations=1)
            # an upper tape partly covered by the next one: extend it to its own thickness
            if j + 1 < len(regs) and regs[j + 1]['box'][0] < r['box'][1] + 6:
                low = ndi.binary_dilation(regs[j + 1]['mask'], iterations=2)
                cols = np.nonzero(m.any(0))[0]
                tops = np.array([np.nonzero(m[:, x])[0].min() for x in cols])
                bots = np.array([np.nonzero(m[:, x])[0].max() for x in cols])
                touching = low[np.minimum(bots + 2, H - 1), cols]
                th = np.median((bots - tops)[~touching]) if (~touching).any() else np.median(bots - tops)
                for x, t0_, tch in zip(cols, tops, touching):
                    if tch: m[t0_:int(t0_ + th) + 1, x] = True
            rgb = f.copy()
            if kind == 'red':
                # the white type printed on this sticker travels with it
                ys_, xs_ = np.nonzero(r['mask'])
                hull = cv2.convexHull(np.c_[xs_, ys_].astype(np.int32))
                zone = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(zone, hull, 1)
                zone = ndi.binary_dilation(zone > 0, iterations=7)
                on = o['white'] * zone
                m = m | (on > 0.05)
                white_left[zone] = 0
            if kind == 'yellow':
                # black type that overhangs the tape's lower edge: give it tape underneath so it never
                # reads as clipped while the tape is on its own
                dark = (L.gray(f) < 90)
                below = ndi.binary_dilation(m, structure=np.array([[0], [1], [1]], bool), iterations=12) & ~m
                txt = ndi.binary_dilation(dark & m, iterations=1)
                over_ = ndi.binary_dilation(below & dark & ndi.binary_dilation(txt, iterations=3), iterations=3) & below
                if over_.any():
                    col = np.median(f[m & ~dark], 0)
                    rgb = rgb.copy(); rgb[over_ & ~dark] = col
                    m = m | over_
            a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)[..., None]
            y0, y1, x0, x1 = r['box']
            tapes.append({'kind': kind, 'rgba': np.concatenate([rgb, a], 2), 'box': r['box'],
                          'cx': (x0 + x1) / 2, 'cy': (y0 + y1) / 2, 'x0': x0, 'x1': x1})
    lay['tapes'] = tapes
    # white type: one layer per line (logo ends up as its own "line")
    lines = white_lines(white_left)
    for ln in lines:
        rgba = np.zeros((H, W, 4), np.float32); rgba[..., :3] = 255; rgba[..., 3] = ln['alpha']
        ln['rgba'] = rgba
        y0, y1, x0, x1 = ln['box']; ln['cx'] = (x0 + x1) / 2; ln['cy'] = (y0 + y1) / 2
        ln['is_logo'] = (y1 - y0) < 110 and (x1 - x0) < 140
        ln['cuts'] = letter_cuts(ln['alpha'])[0]
    lay['lines'] = lines
    if photo:
        lay['faces'] = L.faces(o)
        lay['band'] = o['band']
    else:
        bg, ship, M, dy = L.plate(o)
        sw = cv2.warpAffine(ship, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        a = sw[..., 3:4] / 255.
        comp = bg[dy:dy + H] * (1 - a) + sw[..., :3] * a
        cover = o['white'] > 0.02
        for t in o['red_tape'] + o['yel_tape']: cover |= t['mask']
        cover = cv2.GaussianBlur(cv2.dilate(cover.astype(np.uint8), np.ones((19, 19))).astype(np.float32), (0, 0), 4)[..., None]
        lay['plate'] = f * (1 - cover) + comp * cover
    return lay


# ---------------------------------------------------------------- schedule
def schedule(lay, photo):
    """Assign start times to every element by its role and vertical order."""
    ev = []
    lines, tapes = lay['lines'], lay['tapes']
    if photo:
        btop = lay['o']['band_top'].min(); bbot = lay['o']['band_bot'].max()
        above = [l for l in lines if l['box'][1] <= btop + 5]
        below = [l for l in lines if l['box'][0] >= bbot - 5]
        for i, l in enumerate(sorted(above, key=lambda l: l['cy'])):
            ev.append(('text', l, -0.05 + 0.16 * i))
        t_head = -0.05 + 0.16 * len(above)
        for i, tp in enumerate([tp for tp in tapes if tp['cy'] < btop]):
            ev.append(('tape', tp, t_head + 0.05 + 0.15 * i))
        lay['band_t0'] = 0.35
        t = 1.15
        items = [('text', l) for l in below if not l['is_logo']] + [('tape', tp) for tp in tapes if tp['cy'] > bbot]
        items.sort(key=lambda it: (it[1]['cy'], 0 if it[0] == 'text' else 1))
        for kind, el in items:
            # white text sitting on a red tape: text first, tape slaps in behind it
            ev.append((kind, el, t)); t += 0.2
        logos = [l for l in lines if l['is_logo']]
        for l in logos: ev.append(('logo', l, t + 0.05))
    else:
        body = sorted([l for l in lines if not l['is_logo']], key=lambda l: l['cy'])
        red = [tp for tp in tapes if tp['kind'] == 'red']
        small = [l for l in body if (l['box'][1] - l['box'][0]) < 60]   # sub-line
        big = [l for l in body if all(l is not q for q in small)]
        t = -0.05
        for l in big: ev.append(('text', l, t)); t += 0.2
        t += 0.05
        for tp in red: ev.append(('tape', tp, t)); t += 0.3
        for l in small: ev.append(('text', l, t + 0.05)); t += 0.12
        for l in [l for l in lines if l['is_logo']]: ev.append(('logo', l, t + 0.1))
    return ev


# ---------------------------------------------------------------- faces
ANCHORS = {'hegseth': (0.55, 0.75), 'trump': (0.5, 0.45), 'vance': (0.25, 0.15)}   # push-in focus in strip bbox
PUSH = {'hegseth': 0.055, 'trump': 0.045, 'vance': 0.06}
STRIP_ORDER = ['trump', 'hegseth', 'vance']        # slap-in order (A/C)


def face_strips(lay, t, treatment, rng):
    W, H = lay['W'], lay['H']
    fr = lay['faces']
    canvas = np.zeros((H, W, 4), np.float32)
    shadow = np.zeros((H, W), np.float32)
    t0 = lay['band_t0']
    for name in L.FACES:
        r = fr[name]; m = r['mask']
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ax = x0 + ANCHORS[name][0] * (x1 - x0); ay = y0 + ANCHORS[name][1] * (y1 - y0)
        # slow push from the moment the strip lands
        pp = ease_in_out((t - (t0 + 0.4)) / (DUR - t0 - 0.4))
        s = 1.0 + PUSH[name] * pp
        extra = affine_about(ax, ay, s)
        gray = L.render_face(r, W, H, extra[:2])
        rgba = np.zeros((H, W, 4), np.float32)
        rgba[..., :3] = gray[..., None]; rgba[..., 3] = m
        if treatment in ('A', 'C'):
            i = STRIP_ORDER.index(name); ts = t - (t0 + 0.13 * i)
            if ts <= 0: continue
            p = ts / 0.32
            k = ease_out_back(p, 1.9)
            sc = 1.16 - 0.16 * k
            rot = [-3.0, 2.5, -2.0][i] * (1 - k)
            dy = -30 * (1 - ease_out_cubic(p))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            M = affine_about(cx, cy, sc, rot, 0, dy)
            rgba = warp_layer(rgba, M, W, H)
            rgba[..., 3] *= clamp01(p * 4)
            # contact shadow, strongest while the strip is "in the air"
            sh = cv2.GaussianBlur(rgba[..., 3], (0, 0), 10) * (0.55 * (1 - clamp01(p)) + 0.35)
            shadow = np.maximum(shadow, np.roll(sh, 8, 0))
        canvas[..., :3] = canvas[..., :3] * (1 - rgba[..., 3:4]) + rgba[..., :3] * rgba[..., 3:4]
        canvas[..., 3] = canvas[..., 3] * (1 - rgba[..., 3]) + rgba[..., 3]
    if treatment == 'B':
        top, bot = lay['o']['band_top'], lay['o']['band_bot']
        half = (bot - top) / 2
        p = ease_out_cubic((t - t0) / 0.75)
        d = half * (1 - p)
        yy = np.arange(H)[:, None]
        mid = ((top + bot) / 2)[None]
        open_m = ((yy >= top[None] + d[None] - 0.5) & (yy <= bot[None] - d[None] + 0.5)).astype(np.float32)
        if t < t0: open_m[:] = 0
        open_m = cv2.GaussianBlur(open_m, (0, 0), 0.7)
        canvas[..., 3] *= open_m
        # thin paper fibre along the tearing edges while it opens
        if 0 < p < 1:
            edge = np.abs(cv2.Sobel(open_m, cv2.CV_32F, 0, 1, ksize=3))
            edge = np.clip(cv2.GaussianBlur(edge, (0, 0), 1.2) * 2.5, 0, 1) * (1 - p) * 0.8
            canvas[..., :3] = canvas[..., :3] * (1 - edge[..., None]) + 235 * edge[..., None]
            canvas[..., 3] = np.maximum(canvas[..., 3], edge)
    if treatment == 'R':
        canvas = rip_cover(lay, canvas, t)
    return canvas, shadow


# ---------------------------------------------------------------- rip reveal
RIP_T0, RIP_DUR = 0.45, 0.42
def _noise1d(n, seed, scale, amp):
    r = np.random.default_rng(seed)
    k = r.normal(0, 1, n // scale + 3)
    x = np.interp(np.arange(n) / scale, np.arange(len(k)), k)
    x += 0.10 * cv2.GaussianBlur(r.normal(0, 1, (n, 1)).astype(np.float32), (0, 0), 1.0).ravel() * 3   # fine fibre jitter
    return x * amp


def rip_cover(lay, faces, t):
    """Faces sit under black paper; the band of paper is torn off left->right, peeling up and away."""
    W, H = lay['W'], lay['H']
    band = lay['band'].astype(np.float32)
    top, bot = lay['o']['band_top'], lay['o']['band_bot']
    ys = np.arange(H)[:, None]; xs = np.arange(W)[None]
    mid = float(np.median((top + bot) / 2))
    if 'rip_tex' not in lay:
        g = np.random.default_rng(3).normal(0, 1, (H, W)).astype(np.float32)
        lay['rip_tex'] = np.zeros((H, W), np.float32)                  # same black as the page (grain added later)
        lay['rip_back'] = 24 + 6 * cv2.GaussianBlur(g, (0, 0), 1.2)    # back of the paper, a touch lighter
        lay['rip_front'] = _noise1d(H, 11, 14, 14) + (np.arange(H) - H / 2) * 0.35   # jagged, slanted tear front
    tex = lay['rip_tex']
    tt = q(t - RIP_T0) if t >= RIP_T0 else -1
    p = clamp01(tt / RIP_DUR) if tt >= 0 else 0.0
    p = p ** 1.6                                     # the tear accelerates once it gets going
    span = W * 1.35
    xp = -0.15 * W + span * p + lay['rip_front'][:, None]        # tear front per row
    remain = band * (xs >= xp)                       # paper still covering the faces
    removed = band * (xs < xp)
    out = faces.copy()
    # remaining paper over the faces
    paper = np.zeros((H, W, 4), np.float32)
    paper[..., :3] = tex[..., None]; paper[..., 3] = remain
    out[..., :3] = out[..., :3] * (1 - remain[..., None]) + paper[..., :3] * remain[..., None]
    out[..., 3] = np.maximum(out[..., 3] * (1 - remain) + remain, out[..., 3])
    if p <= 0:
        return out
    # white paper core showing along freshly torn edges (tear front + band edges already ripped),
    # fading out once the tear is done so the final frame matches the design
    fade = 1 - clamp01((tt - RIP_DUR) / 0.35) if tt >= 0 else 1
    if fade > 0:
        if 'rip_w' not in lay:
            lay['rip_w'] = np.clip(3.5 + _noise1d(H, 21, 6, 1.6), 1.5, 7)[:, None]
        inner = ndi.binary_erosion(band > 0, iterations=2)
        fib_front = ((xs >= xp) & (xs < xp + lay['rip_w'])).astype(np.float32) * inner
        rim = np.abs(cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)) * (xs < xp)
        fib = np.clip(cv2.GaussianBlur(fib_front + rim * 0.5, (0, 0), 0.8) * 1.2, 0, 0.9) * fade
        out[..., :3] = out[..., :3] * (1 - fib[..., None]) + 225 * fib[..., None]
        out[..., 3] = np.maximum(out[..., 3], fib)
    # the torn-off piece peels up behind the tear front: the further behind the front, the higher it has
    # lifted, so it reads as a strip being ripped back and away (shown from its slightly lighter back)
    if tt < RIP_DUR + 4 * STEP:
        k = clamp01((tt - RIP_DUR) / (4 * STEP)) if tt > RIP_DUR else 0
        xf = xp.mean()
        behind = np.clip(xf - xs, 0, None)                       # distance behind the front
        lift = behind * 0.85 + 900 * k ** 1.5                    # pixels lifted (up)
        side = behind * 0.10                                     # and drawn back toward the tear a little
        mx = np.broadcast_to(xs + side, (H, W)).astype(np.float32)
        my = (ys + lift).astype(np.float32)
        flap_a = cv2.remap(removed, mx, my, cv2.INTER_LINEAR, borderValue=0)
        col = cv2.remap(lay['rip_back'], mx, my, cv2.INTER_LINEAR, borderValue=0)
        edge = np.clip(cv2.GaussianBlur(cv2.dilate(np.abs(cv2.Laplacian(flap_a, cv2.CV_32F)), np.ones((3, 3))), (0, 0), 1.0) * 1.6, 0, 0.85)
        colr = col * (1 - edge) + 220 * edge
        sh = cv2.GaussianBlur(flap_a, (0, 0), 16) * 0.65
        sh = np.roll(np.roll(sh, 22, 0), 8, 1)
        out[..., :3] *= (1 - sh[..., None] * out[..., 3:4])
        out[..., :3] = out[..., :3] * (1 - flap_a[..., None]) + colr[..., None] * flap_a[..., None]
        out[..., 3] = np.maximum(out[..., 3], flap_a)
    return out


def photocopy(rgb, band_alpha, t, fi, rng):
    """Leaked-document flicker on the photo band only: exposure/contrast jitter, toner speckle, tiny slips."""
    if t < 0.5: return rgb
    a = band_alpha[..., None]
    r2 = np.random.default_rng(1000 + fi // 2)      # flicker holds for 2 frames (reads as film, not noise)
    gain = 1 + r2.normal(0, 0.035)
    con = 1 + r2.normal(0, 0.05)
    shift = int(r2.choice([0, 0, 0, 0, 0, 0, 2, -2]))
    b = rgb.copy()
    if shift: b = np.roll(b, shift, 1)
    b = (b - 128) * con + 128
    b *= gain
    speck = (r2.random(rgb.shape[:2]) > 0.99992).astype(np.float32)
    speck = cv2.GaussianBlur(speck, (0, 0), 0.9) * 255 * 2.2
    b = b - np.minimum(speck, 140)[..., None] * (r2.random() > 0.6)
    return rgb * (1 - a) + np.clip(b, 0, 255) * a


# ---------------------------------------------------------------- frame
def frame(lay, ev, t, fi, treatment, photo, rng, grain):
    W, H = lay['W'], lay['H']
    if photo:
        img = np.zeros((H, W, 3), np.float32)
        faces, shadow = face_strips(lay, t, treatment, rng)
        img *= (1 - shadow[..., None])
        img = over(img, faces)
        if treatment == 'C':
            img = photocopy(img, faces[..., 3], t, fi, rng)
    else:
        p = ease_in_out(t / DUR)
        M = affine_about(W * 0.62, H * 0.35, 1.0 + 0.045 * p, 0.0, -14 * p, 6 * p)
        img = cv2.warpAffine(lay['plate'], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # tapes first (they sit under the white type), then type, then logo
    for kind, el, ts in sorted(ev, key=lambda e: {'tape': 0, 'text': 1, 'logo': 2}[e[0]]):
        dt = t - ts
        if kind == 'tape':
            img = draw_tape(img, el, dt, W, H)
        elif kind == 'text':
            img = draw_text(img, el, dt, W, H)
        else:
            p = clamp01(q(max(dt, 0)) / 0.3) if dt >= 0 else 0
            if p <= 0: continue
            rgba = el['rgba'].copy(); rgba[..., 3] *= ease_out_cubic(p)
            img = over(img, warp_layer(rgba, affine_about(el['cx'], el['cy'], 0.85 + 0.15 * ease_out_back(p)), W, H))
    # film grain (fixed seed per frame so renders are repeatable)
    g = grain[fi % len(grain)]
    img = img + g[..., None] * (1.4 if treatment == 'C' else 1.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def render(version, treatment, size, dur=DUR, still=None):
    photo = treatment != 'T'
    lay = build_layers(version, size, photo)
    ev = schedule(lay, photo)
    W, H = lay['W'], lay['H']
    OW, OH = SIZES[size]
    crop = (H - OH) // 2
    rng = np.random.default_rng(7)
    grain = [cv2.GaussianBlur(np.random.default_rng(i).normal(0, 5.0, (H, W)).astype(np.float32), (0, 0), 0.7) for i in range(12)]
    os.makedirs(OUT, exist_ok=True)
    if still is not None:
        out = []
        for ts in still:
            fr = frame(lay, ev, ts, int(ts * FPS), treatment, photo, rng, grain)[crop:crop + OH]
            out.append(fr)
        return out, lay
    path = os.path.join(OUT, f'{version}_{treatment}_{size}.mp4')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(round(dur * FPS))
    for fi in range(n):
        t = fi / FPS
        fr = frame(lay, ev, t, fi, treatment, photo, rng, grain)[crop:crop + OH]
        pr.stdin.write(np.ascontiguousarray(fr).tobytes())
    pr.stdin.close(); pr.wait()
    return path, lay


if __name__ == '__main__':
    v, tr, sz = sys.argv[1], sys.argv[2], sys.argv[3]
    print(render(v, tr, sz)[0])
