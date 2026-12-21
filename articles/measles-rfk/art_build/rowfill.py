"""Row-interpolated plate: fills a hole by interpolating each row between the colours just outside it, then softens
vertically, so horizontal structure (the vial's edge) carries through and no silhouette is left behind."""
import numpy as np, cv2


def rowfill(img, hole, pad=6, vsig=14):
    src = cv2.GaussianBlur(img, (0, 0), 2.5)
    out = img.copy().astype(np.float32); H, W = hole.shape
    for y in range(H):
        row = hole[y]
        if not row.any(): continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        for s, e in zip(starts, ends):
            L = src[y, max(s - pad, 0):max(s - 1, 1)].mean(0) if s > 1 else src[y, min(e + 1, W - 1)]
            R = src[y, min(e + 1, W - 1):min(e + pad, W)].mean(0) if e < W - 1 else L
            u = np.linspace(0, 1, e - s)[:, None]
            out[y, s:e] = L * (1 - u) + R * u
    sm = cv2.GaussianBlur(out, (0, 0), sigmaX=2, sigmaY=vsig)
    hs = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]
    return img * (1 - hs) + sm * hs
