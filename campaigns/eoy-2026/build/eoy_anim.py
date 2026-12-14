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
# Best guess until the Bulwark Daily intro is in hand: the strip is slapped on from the left -
# a fast left-to-right lay-down wipe while it settles from a slight over-scale and tilt.
TAPE_DUR = 0.30
def tape_state(t):
    """t = seconds since this tape started. returns (reveal 0..1, scale, rot, alpha)."""
    p = t / TAPE_DUR
    if p <= 0: return 0.0, 1.0, 0.0, 0.0
    reveal = ease_out_cubic(p * 1.15)
    k = ease_out_back(p, 2.2)
    scale = 1.10 - 0.10 * k
    rot = -3.5 * (1 - k)
    return reveal, scale, rot, 1.0


def text_state(t, dur=0.26):
    p = t / dur
    if p <= 0: return 0.0, 1.0
    k = ease_out_back(p, 1.6)
    return clamp01(p * 3.0), 1.22 - 0.22 * k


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
    wmask = (o['white'] > 0.08).astype(np.uint8)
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
                hole = (cv2.dilate(wmask, np.ones((5, 5))) > 0) & m
                rgb = cv2.inpaint(np.clip(f, 0, 255).astype(np.uint8), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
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
    lines = white_lines(o['white'])
    for ln in lines:
        rgba = np.zeros((H, W, 4), np.float32); rgba[..., :3] = 255; rgba[..., 3] = ln['alpha']
        ln['rgba'] = rgba
        y0, y1, x0, x1 = ln['box']; ln['cx'] = (x0 + x1) / 2; ln['cy'] = (y0 + y1) / 2
        ln['is_logo'] = (y1 - y0) < 110 and (x1 - x0) < 140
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
            ev.append(('text', l, -0.12 + 0.12 * i))
        t_head = -0.12 + 0.12 * len(above)
        for tp in tapes:
            if tp['cy'] < btop: ev.append(('tape', tp, t_head + 0.22))
        lay['band_t0'] = 0.30
        t = 1.05
        items = [('text', l) for l in below if not l['is_logo']] + [('tape', tp) for tp in tapes if tp['cy'] > bbot]
        items.sort(key=lambda it: (it[1]['cy'], 0 if it[0] == 'text' else 1))
        for kind, el in items:
            # white text sitting on a red tape: text first, tape slaps in behind it
            ev.append((kind, el, t)); t += 0.16 if kind == 'text' else 0.22
        logos = [l for l in lines if l['is_logo']]
        for l in logos: ev.append(('logo', l, t + 0.05))
    else:
        body = sorted([l for l in lines if not l['is_logo']], key=lambda l: l['cy'])
        red = [tp for tp in tapes if tp['kind'] == 'red']
        small = [l for l in body if (l['box'][1] - l['box'][0]) < 60]   # sub-line
        big = [l for l in body if all(l is not q for q in small)]
        t = -0.12
        for l in big: ev.append(('text', l, t)); t += 0.13
        t += 0.12
        for tp in red: ev.append(('tape', tp, t)); t += 0.25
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
    return canvas, shadow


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
            reveal, sc, rot, al = tape_state(dt)
            if al <= 0: continue
            rgba = el['rgba'].copy()
            x0, x1 = el['x0'], el['x1']
            edge = x0 - 20 + (x1 - x0 + 40) * reveal
            ramp = np.clip((edge - np.arange(W)) / 14.0, 0, 1)[None]
            rgba[..., 3] *= ramp
            M = affine_about(el['x0'], el['cy'], sc, rot)
            img = over(img, warp_layer(rgba, M, W, H))
        elif kind == 'text':
            al, sc = text_state(dt)
            if al <= 0: continue
            rgba = el['rgba'].copy(); rgba[..., 3] *= al
            img = over(img, warp_layer(rgba, affine_about(el['cx'], el['cy'], sc), W, H))
        else:
            p = clamp01(dt / 0.35)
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
