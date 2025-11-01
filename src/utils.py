
import numpy as np
import cv2

def to_bgr(img):
    if isinstance(img, np.ndarray):
        arr = img
    else:
        arr = np.array(img)[:, :, :3]
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if arr.shape[2] == 3 and arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr

def to_rgb(arr):
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    elif arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    return arr

def safe_resize(img, max_side=1200):
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    scale = max_side / s
    return cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
