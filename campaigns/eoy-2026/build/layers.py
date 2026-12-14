"""Pull animatable layers out of a finished EOY ad (flat JPG) plus the design elements."""
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EL = os.path.join(ROOT, 'elements')
FACES = ['hegseth', 'trump', 'vance']   # left -> right

def load_rgb(p):
    return np.array(Image.open(p).convert('RGB')).astype(np.float32)

_sift = None
def register(src_gray, flat_gray):
    global _sift
    _sift = _sift or cv2.SIFT_create(8000)
    ks, ds = _sift.detectAndCompute(src_gray, None)
    kf, df = _sift.detectAndCompute(flat_gray, None)
    m = cv2.BFMatcher().knnMatch(ds, df, k=2)
    good = [a for a, b in m if a.distance < 0.75 * b.distance]
    A = np.float32([ks[a.queryIdx].pt for a in good]); B = np.float32([kf[a.trainIdx].pt for a in good])
    M, inl = cv2.estimateAffinePartial2D(A, B, ransacReprojThreshold=4)
    return M

def gray(img):  # perceptual gray, float 0..255
    return img[..., 0] * .299 + img[..., 1] * .587 + img[..., 2] * .114

def quantile_lut(src_vals, dst_vals):
    qs = np.linspace(0, 1, 257)
    a = np.quantile(src_vals, qs); b = np.quantile(dst_vals, qs)
    a = np.maximum.accumulate(a + np.arange(257) * 1e-4)
    x = np.arange(256)
    return np.interp(x, a, b).astype(np.float32)

def warp(img, M, W, H, extra=None):
    M = M.copy()
    if extra is not None:
        M = (np.vstack([extra, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2]
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def fill_holes(m):
    return ndi.binary_fill_holes(m)

def extract(flat_path, photo=True):
    f = load_rgb(flat_path); H, W = f.shape[:2]
    g = gray(f)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    out = {'W': W, 'H': H, 'flat': f}
    # --- colour regions
    red = (R > 140) & (G < 110) & (B < 110) & (R - G > 80)
    yel = (R > 170) & (G > 110) & (B < 110) & (R - B > 100)
    out['red_tape'] = _tape_regions(red, H)
    out['yel_tape'] = _tape_regions(yel, H)
    tape_any = np.zeros((H, W), bool)
    for t in out['red_tape'] + out['yel_tape']:
        tape_any |= t['mask']
    # --- face band: rows mostly covered by bright photo; edges found by walking out from the core
    band = None
    nbk = (g > 26) & ~ndi.binary_dilation(tape_any, iterations=6)
    core = ndi.binary_opening((g > 70).mean(1) > 0.45, iterations=8)
    if photo and core.sum() > 0.15 * H:
        lab, n = ndi.label(core)
        k = np.argmax(ndi.sum(core, lab, range(1, n + 1))) + 1
        r = np.nonzero(lab == k)[0]; r0, r1 = r.min(), r.max()
        top = np.zeros(W); bot = np.zeros(W)
        # black run of >=4 px ends the strip
        blk = ~nbk
        run = ndi.uniform_filter1d(blk.astype(float), 4, axis=0) > 0.99
        for x in range(W):
            up = np.nonzero(run[:r0 + 20, x])[0]
            top[x] = (up.max() + 3) if len(up) else 0
            dn = np.nonzero(run[r1 - 20:, x])[0]
            bot[x] = (r1 - 20 + dn.min() - 2) if len(dn) else H - 1
        top = ndi.median_filter(top, 5); bot = ndi.median_filter(bot, 5)
        yy = np.arange(H)[:, None]
        band = (yy >= top[None]) & (yy <= bot[None])
        out['band_top'] = top; out['band_bot'] = bot
    out['band'] = band
    # --- white text (outside band); on tape too
    minc = np.minimum(np.minimum(R, G), B)
    wa = np.clip((minc - 95) / 120., 0, 1)
    if band is not None:
        wa[ndi.binary_dilation(band, iterations=3)] = 0
    out['white'] = wa
    # black text on yellow
    out['black_on_yel'] = []
    for t in out['yel_tape']:
        inner = t['mask']
        ba = np.clip((150 - g) / 110., 0, 1) * inner
        out['black_on_yel'].append(ba)
    return out

def _tape_regions(m0, H):
    m = ndi.binary_opening(m0, iterations=1)
    lab, n = ndi.label(m)
    regs = []
    for k in range(1, n + 1):
        mk = lab == k
        if mk.sum() < 4000: continue
        ys, xs = np.nonzero(mk)
        # fill text holes: close strongly then fill
        box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        sub = mk[box[0]:box[1], box[2]:box[3]]
        sub = fill_holes(ndi.binary_closing(np.pad(sub, 20), iterations=12))[20:-20, 20:-20]
        full = np.zeros_like(mk); full[box[0]:box[1], box[2]:box[3]] = sub
        # keep thin slivers the opening removed (e.g. tape showing under a descender)
        raw = np.zeros_like(mk); raw[box[0]:box[1], box[2]:box[3]] = m0[box[0]:box[1], box[2]:box[3]]
        full = fill_holes(full | (raw & ndi.binary_dilation(full, iterations=4)))
        regs.append({'mask': full, 'box': box})
    regs.sort(key=lambda r: r['box'][0])
    return regs

def _cut_path(D, band, xa, xb, step=3, lam=2.0):
    """Smooth vertical path x(y): pixels left of x prefer the left face (D<0 => left better)."""
    H, W = D.shape
    rows = np.nonzero(band.any(1))[0]
    C = np.cumsum(np.where(band, D, 0), 1)[:, xa:xb]   # cost of placing cut at x: sum of D left of x
    # cost = sum_{x'<x} D  (left face pays Eh, right pays Et => minimise prefix of (Eh-Et))
    n = xb - xa
    acc = C[rows[0]].copy(); back = []
    for y in rows[1:]:
        best = np.full(n, np.inf); arg = np.zeros(n, int)
        for d in range(-step, step + 1):
            sh = np.full(n, np.inf)
            if d >= 0: sh[d:] = acc[:n - d] + lam * abs(d)
            else: sh[:d] = acc[-d:] + lam * abs(d)
            m = sh < best; best[m] = sh[m]; arg[m] = (np.arange(n) - d)[m]
        acc = best + C[y]; back.append(arg)
    path = np.zeros(len(rows), int); path[-1] = int(np.argmin(acc))
    for i in range(len(rows) - 2, -1, -1):
        path[i] = back[i][path[i + 1]]
    X = np.zeros(H, int); X[rows] = path + xa
    X[:rows[0]] = X[rows[0]]; X[rows[-1]:] = X[rows[-1]]
    return X

def bw(img, w):
    return np.clip(img[..., 0] * w[0] + img[..., 1] * w[1] + img[..., 2] * w[2] + w[3], 0, 255)

def faces(out, iters=3):
    """Register each source face to the band, fit B&W mix + tone curve, find the torn cut lines."""
    f = out['flat']; band = out['band']; W, H = out['W'], out['H']
    fg = gray(f)
    res = {}
    for name in FACES:
        img = load_rgb(os.path.join(EL, name + '.png'))
        M = register(gray(img).astype(np.uint8), fg.astype(np.uint8))
        wimg = warp(img, M, W, H)
        valid = warp(np.ones(img.shape[:2], np.uint8) * 255, M, W, H) > 128
        res[name] = {'img': img, 'M': M, 'valid': valid, 'wimg': wimg}
    X1 = np.full(H, W * 0.33); X2 = np.full(H, W * 0.68)
    inner = ndi.binary_erosion(band, iterations=10)
    xx = np.arange(W)[None]
    for it in range(iters):
        regs = [xx < X1[:, None] - 30, (xx > X1[:, None] + 30) & (xx < X2[:, None] - 30), xx > X2[:, None] + 30]
        E = []
        for name, rg in zip(FACES, regs):
            r = res[name]; sel = inner & rg & r['valid']
            P = r['wimg'][sel]; y = fg[sel]
            A = np.c_[P, np.ones(len(P))]
            w = np.linalg.lstsq(A, y, rcond=None)[0]
            g0 = bw(r['wimg'], w)
            lut = quantile_lut(g0[sel], y)
            r['w'], r['lut'] = w, lut
            pred = lut[g0.astype(np.uint8)]
            e = np.abs(pred - fg); e[~r['valid']] = 300
            E.append(cv2.GaussianBlur(np.minimum(e, 300), (0, 0), 2))
        X1 = _cut_path(E[0] - E[1], band, int(W * 0.08), int(W * 0.62)).astype(float)
        X2 = _cut_path(E[1] - E[2], band, int(W * 0.40), int(W * 0.95)).astype(float)
    regs = [xx < X1[:, None], (xx >= X1[:, None]) & (xx < X2[:, None]), xx >= X2[:, None]]
    for name, rg in zip(FACES, regs):
        res[name]['mask'] = band & rg
    out['cuts'] = (X1, X2)
    return res

def render_face(r, W, H, extra=None):
    """Graded B&W render of a face at canvas size; extra = 2x3 affine applied after registration."""
    wimg = warp(r['img'], r['M'], W, H, extra)
    return r['lut'][bw(wimg, r['w']).astype(np.uint8)]

def plate(out):
    """Rebuild the type-only background (texture + ghost ship) aligned to this flat."""
    f = out['flat']; H, W = out['H'], out['W']
    bg = load_rgb(os.path.join(EL, 'bg_texture.png'))
    ship = np.array(Image.open(os.path.join(EL, 'ship_ghost.png'))).astype(np.float32)
    textmask = out['white'] > 0.05
    for t in out['red_tape'] + out['yel_tape']: textmask |= t['mask']
    keep = ~(cv2.dilate(textmask.astype(np.uint8), np.ones((25, 25))) > 0)
    fg = cv2.GaussianBlur(gray(f), (0, 0), 3)
    sa = ship[..., 3]
    # ECC: ship alpha -> flat gray (correlation, brightness-invariant)
    tpl = np.zeros((H, W), np.float32); h = min(H, sa.shape[0]); tpl[:h] = sa[:h]
    tpl = cv2.GaussianBlur(tpl, (0, 0), 3)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    small = 4
    Ws, Hs = W // small, H // small
    fgs = cv2.resize(fg, (Ws, Hs)); ks = cv2.resize(keep.astype(np.uint8), (Ws, Hs))
    fs = cv2.resize(f, (Ws, Hs)); bgs = cv2.resize(bg, (Ws, bg.shape[0] // small))
    ships = cv2.resize(ship, (ship.shape[1] // small, ship.shape[0] // small))
    def score(sc, t):
        Mf = np.float32([[sc, 0, t[0] / small], [0, sc, t[1] / small]])
        sw = cv2.warpAffine(ships, Mf, (Ws, Hs)); a = sw[..., 3:4] / 255.
        e = []
        for dy in range(0, bgs.shape[0] - Hs + 1, 2):
            comp = bgs[dy:dy + Hs] * (1 - a) + sw[..., :3] * a
            e.append(np.abs(comp - fs).mean(2)[ks > 0].mean())
        return min(e)
    cands = []
    for sc in np.arange(0.80, 1.205, 0.02):
        t2 = cv2.resize(cv2.warpAffine(tpl, np.float32([[sc, 0, 0], [0, sc, 0]]), (W, H)), (Ws, Hs))
        bestc = None
        for dx in range(-200, 201, 100):
            for dy in range(-200, 201, 100):
                M = np.float32([[1, 0, -dx / small], [0, 1, -dy / small]])
                try:
                    cc, M2 = cv2.findTransformECC(t2, fgs, M, cv2.MOTION_TRANSLATION, crit, ks, 3)
                except cv2.error:
                    continue
                if bestc is None or cc > bestc[0]: bestc = (cc, M2[:, 2] * small)
        if bestc is not None:
            cands.append((score(sc, bestc[1]), sc, bestc[1]))
    cands.append((score(1.0, (0., 0.)), 1.0, np.array([0., 0.])))
    cands.sort(key=lambda c: c[0])
    from scipy.optimize import minimize
    bestr = None
    for c in cands[:4]:
        r = minimize(lambda p: score(p[0], (p[1], p[2])), [c[1], c[2][0], c[2][1]], method='Powell',
                     options={'xtol': 1e-3, 'ftol': 1e-3, 'maxiter': 400})
        if bestr is None or r.fun < bestr.fun: bestr = r
    sc, t = bestr.x[0], bestr.x[1:]
    Mf = np.float32([[sc, 0, t[0]], [0, sc, t[1]]])
    best = (0, cv2.invertAffineTransform(Mf))
    M = best[1]
    # warp ship into the flat (ECC gives flat->template map, so warp with the inverse flag)
    shipw = cv2.warpAffine(ship, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = shipw[..., 3:4] / 255.
    beste = None
    for dy in range(0, bg.shape[0] - H + 1, 4):
        comp = bg[dy:dy + H] * (1 - a) + shipw[..., :3] * a
        e = np.abs(comp - f).mean(2)[keep][::9].mean()
        if beste is None or e < beste[0]: beste = (e, dy)
    out['ship_M'] = M; out['bg_dy'] = beste[1]; out['plate_err'] = beste[0]
    return bg, ship, M, beste[1]
