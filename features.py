"""55 handcrafted 2D image features, using a body/chest mask.

This mask is NOT a lung or nodule segmentation. The nine legacy
hog_orient columns are a global gradient histogram, not block-based HOG.
JPG intensities are not Hounsfield units.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, stats

FEATURE_VERSION = "body-texture-55-v2-masked-glcm"
IMG_SIZE = (256, 256)


def otsu_threshold(img_uint8: np.ndarray) -> int:
    hist = np.bincount(img_uint8.ravel(), minlength=256).astype(np.float64)
    total = img_uint8.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    threshold = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    return threshold

def preprocess_ct_image(img_path: str):
    with Image.open(img_path) as im:
        im_gray = ImageOps.exif_transpose(im).convert('L').resize(IMG_SIZE, Image.Resampling.BILINEAR)
        raw = np.asarray(im_gray, dtype=np.uint8)
    thresh = otsu_threshold(raw)
    binary = raw > max(thresh * 0.6, 15)
    labeled, num_features = ndimage.label(binary)
    if num_features > 0:
        sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
        largest_label = int(np.argmax(sizes)) + 1
        chest_mask = labeled == largest_label
        chest_mask = ndimage.binary_fill_holes(chest_mask)
    else:
        chest_mask = np.ones_like(raw, dtype=bool)
    roi_pixels = raw[chest_mask]
    if roi_pixels.size > 0:
        hist, _ = np.histogram(roi_pixels, bins=256, range=(0, 256))
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0
        denom = max(roi_pixels.size - cdf_min, 1)
        lut = np.clip(np.round((cdf - cdf_min) * 255.0 / denom), 0, 255).astype(np.uint8)
        enhanced = lut[raw]
        enhanced[~chest_mask] = 0
    else:
        enhanced = raw.copy()
    return (raw, chest_mask, enhanced)

def compute_glcm_features(img_uint8: np.ndarray, distances=(1, 3), levels=16, mask=None) -> dict:
    quantized = img_uint8.astype(np.int32) * levels // 256
    quantized = np.clip(quantized, 0, levels - 1)
    angles = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
    diff_sq = (i_idx - j_idx) ** 2
    diff_abs = np.abs(i_idx - j_idx)
    homog_w = 1.0 / (1.0 + diff_sq)
    feats = {}
    H, W = quantized.shape
    for d in distances:
        props = {'contrast': [], 'dissimilarity': [], 'homogeneity': [], 'energy': [], 'correlation': []}
        for dy, dx in angles:
            dy_d, dx_d = (dy * d, dx * d)
            y1_start = max(0, -dy_d)
            y1_end = min(H, H - dy_d)
            x1_start = max(0, -dx_d)
            x1_end = min(W, W - dx_d)
            p1 = quantized[y1_start:y1_end, x1_start:x1_end]
            p2 = quantized[y1_start + dy_d:y1_end + dy_d, x1_start + dx_d:x1_end + dx_d]
            glcm = np.zeros((levels, levels), dtype=np.float64)
            valid = np.ones(p1.shape, dtype=bool) if mask is None else (mask[y1_start:y1_end, x1_start:x1_end] & mask[y1_start + dy_d:y1_end + dy_d, x1_start + dx_d:x1_end + dx_d])
            np.add.at(glcm, (p1[valid], p2[valid]), 1.0)
            glcm = glcm + glcm.T
            total = glcm.sum()
            if total > 0:
                glcm /= total
            props['contrast'].append(np.sum(glcm * diff_sq))
            props['dissimilarity'].append(np.sum(glcm * diff_abs))
            props['homogeneity'].append(np.sum(glcm * homog_w))
            props['energy'].append(np.sqrt(np.sum(glcm ** 2)))
            mu_i = np.sum(i_idx * glcm)
            mu_j = np.sum(j_idx * glcm)
            std_i = np.sqrt(np.sum((i_idx - mu_i) ** 2 * glcm))
            std_j = np.sqrt(np.sum((j_idx - mu_j) ** 2 * glcm))
            if std_i > 1e-08 and std_j > 1e-08:
                corr = np.sum((i_idx - mu_i) * (j_idx - mu_j) * glcm) / (std_i * std_j)
            else:
                corr = 0.0
            props['correlation'].append(corr)
        for k, vals in props.items():
            feats[f'glcm_{k}_d{d}'] = float(np.mean(vals))
    return feats

def compute_lbp_histogram(img_uint8: np.ndarray, mask: np.ndarray, n_bins=16) -> dict:
    img = img_uint8.astype(np.int16)
    center = img[1:-1, 1:-1]
    neighbors = [img[0:-2, 0:-2], img[0:-2, 1:-1], img[0:-2, 2:], img[1:-1, 2:], img[2:, 2:], img[2:, 1:-1], img[2:, 0:-2], img[1:-1, 0:-2]]
    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit, nb in enumerate(neighbors):
        lbp |= (nb >= center).astype(np.uint8) << bit
    roi_lbp = lbp[mask[1:-1, 1:-1]]
    if roi_lbp.size == 0:
        roi_lbp = lbp.ravel()
    hist, _ = np.histogram(roi_lbp, bins=n_bins, range=(0, 256), density=False)
    hist = hist.astype(float) / max(hist.sum(), 1)
    return {f'lbp_bin_{i}': float(hist[i]) for i in range(n_bins)}

def compute_gradient_and_spatial(img_uint8: np.ndarray, mask: np.ndarray) -> dict:
    img_f = img_uint8.astype(np.float64)
    gx = ndimage.sobel(img_f, axis=1)
    gy = ndimage.sobel(img_f, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    roi_mag = mag[mask]
    if roi_mag.size == 0:
        roi_mag = mag.ravel()
    feats = {'grad_mean': float(np.mean(roi_mag)), 'grad_std': float(np.std(roi_mag)), 'grad_max': float(np.max(roi_mag))}
    roi_ang = ang[mask] if np.any(mask) else ang.ravel()
    orient_hist, _ = np.histogram(roi_ang, bins=9, range=(0, 180), weights=roi_mag)
    norm = np.sum(orient_hist) + 1e-08
    orient_hist = orient_hist / norm
    for i in range(9):
        feats[f'hog_orient_{i}'] = float(orient_hist[i])
    feats['roi_area_ratio'] = float(np.mean(mask))
    H, W = img_f.shape
    quads = [img_f[:H // 2, :W // 2], img_f[:H // 2, W // 2:], img_f[H // 2:, :W // 2], img_f[H // 2:, W // 2:]]
    for q_idx, q in enumerate(quads):
        feats[f'quad_{q_idx}_mean'] = float(np.mean(q))
        feats[f'quad_{q_idx}_std'] = float(np.std(q))
    return feats

def extract_all_features(img_path: str) -> dict:
    raw, mask, enhanced = preprocess_ct_image(img_path)
    roi_raw = raw[mask].astype(np.float64)
    if roi_raw.size == 0:
        roi_raw = raw.ravel().astype(np.float64)
    hist_prob = np.bincount(roi_raw.astype(np.uint8), minlength=256) / max(roi_raw.size, 1)
    hist_prob = hist_prob[hist_prob > 0]
    entropy = float(-np.sum(hist_prob * np.log2(hist_prob)))
    feats = {'int_mean': float(np.mean(roi_raw)), 'int_std': float(np.std(roi_raw)), 'int_var': float(np.var(roi_raw)), 'int_skew': float(stats.skew(roi_raw)) if np.std(roi_raw) > 1e-12 else 0.0, 'int_kurtosis': float(stats.kurtosis(roi_raw)) if np.std(roi_raw) > 1e-12 else 0.0, 'int_entropy': entropy, 'int_p10': float(np.percentile(roi_raw, 10)), 'int_p90': float(np.percentile(roi_raw, 90))}
    feats.update(compute_glcm_features(enhanced, distances=(1, 3), levels=16, mask=mask))
    feats.update(compute_lbp_histogram(enhanced, mask, n_bins=16))
    feats.update(compute_gradient_and_spatial(enhanced, mask))
    return {key: float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)) for key, value in feats.items()}
