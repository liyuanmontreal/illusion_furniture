
import numpy as np
import cv2
from .utils import to_bgr, safe_resize

def displacement_map(img, dx, dy):
    h, w = img.shape[:2]
    map_x, map_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (map_x + dx).astype(np.float32)
    map_y = (map_y + dy).astype(np.float32)
    warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped

def melt(img, strength=30, wavelength=120, phase=0.0, gravity=0.6):
    """Dali-like vertical droop using sinusoidal horizontal drift + vertical sag."""
    bgr = to_bgr(img)
    bgr = safe_resize(bgr, 1200)
    h, w = bgr.shape[:2]

    yy = np.arange(h)[:, None].astype(np.float32)
    # Horizontal waving by row
    dx = (strength * np.sin(2*np.pi * (yy / wavelength) + phase)).astype(np.float32)
    dx = np.repeat(dx, w, axis=1)

    # Vertical sag stronger at bottom (quadratic)
    sag = gravity * ((yy / h) ** 2) * (h * 0.25)
    dy = np.repeat(sag, w, axis=1).astype(np.float32)

    return displacement_map(bgr, dx, dy)

def bend(img, bend_mag=0.25, center=0.5, vertical=True):
    """Cartoon-like bending using quadratic curve around a bend center.
    bend_mag: 0~0.5 recommended, positive = left/up bend.
    center: 0~1 (relative center of bending axis).
    """
    bgr = to_bgr(img); bgr = safe_resize(bgr, 1200)
    h, w = bgr.shape[:2]
    if vertical:
        cy = center * h
        yy = np.arange(h)[:, None].astype(np.float32)
        t = (yy - cy) / max(h, 1)
        dx_line = (bend_mag * (t**2 - 0.25) * w).astype(np.float32)  # quadratic
        dx = np.repeat(dx_line, w, axis=1)
        dy = np.zeros_like(dx, dtype=np.float32)
    else:
        cx = center * w
        xx = np.arange(w)[None, :].astype(np.float32)
        t = (xx - cx) / max(w, 1)
        dy_line = (bend_mag * (t**2 - 0.25) * h).astype(np.float32)
        dy = np.repeat(dy_line, h, axis=0)
        dx = np.zeros_like(dy, dtype=np.float32)
    return displacement_map(bgr, dx, dy)

def twist(img, angle_deg=12, pivot=(0.5, 0.2)):
    """Perspective-like skew from a pivot - approximates a playful twist."""
    bgr = to_bgr(img); bgr = safe_resize(bgr, 1200)
    h, w = bgr.shape[:2]
    px, py = pivot
    cx, cy = px*w, py*h
    ang = np.deg2rad(angle_deg)

    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    dx = np.tan(ang) * (np.array([0, 0, h, h]) - cy)
    dst = np.float32([[0+dx[0],0],[w+dx[1],0],[w+dx[2],h],[0+dx[3],h]])

    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out

def bounce(img, radius=0.4, intensity=0.35, center=(0.5,0.6)):
    """Bulge/pinch using inverse mapping (fisheye-like)."""
    bgr = to_bgr(img); bgr = safe_resize(bgr, 1200)
    h, w = bgr.shape[:2]
    cx, cy = int(center[0]*w), int(center[1]*h)
    R = int(min(w,h)*radius)
    yy, xx = np.indices((h,w), dtype=np.float32)
    dx = xx - cx; dy = yy - cy
    r = np.sqrt(dx*dx + dy*dy)
    mask = r < R
    k = intensity
    r2 = r.copy()
    r2[mask] = r[mask] * (1 - k * (1 - (r[mask]/R)**2))
    scale = np.ones_like(r); scale[mask] = r2[mask]/(r[mask]+1e-6)
    map_x = cx + dx*scale
    map_y = cy + dy*scale
    return cv2.remap(bgr, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def cartoon(img, edge_ksize=5, color_ksize=9, iters=2):
    """Simple cartoonization via bilateral filter + adaptive edges."""
    bgr = to_bgr(img); bgr = safe_resize(bgr, 1200)
    color = bgr.copy()
    for _ in range(iters):
        color = cv2.bilateralFilter(color, d=color_ksize, sigmaColor=50, sigmaSpace=50)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, edge_ksize), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges)

def chain(img, ops):
    """Chain multiple ops: ops = [("bend",{...}), ("melt",{...})]"""
    out = img
    for name, kwargs in ops:
        if name=="melt": out = melt(out, **kwargs)
        elif name=="bend": out = bend(out, **kwargs)
        elif name=="twist": out = twist(out, **kwargs)
        elif name=="bounce": out = bounce(out, **kwargs)
        elif name=="cartoon": out = cartoon(out, **kwargs)
    return out
