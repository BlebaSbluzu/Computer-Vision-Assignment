import numpy as np
import cv2 as cv

def threshold(thresh, img):
    out = img.copy()
    for x in range(0, img.shape[0]):
        for y in range(0, img.shape[1]):
            out[x, y] = 255 if img[x, y] < thresh else 0
    return out

def otsu(img):
    hist = [0] * img.size
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            hist[img[i, j]] += 1
    total_pixels = img.size
    total_sum = sum([t * hist[t] for t in range(256)])
    wB, sumB, varMax, thresh = 0, 0, 0, 0
    for t in range(256):
        wB += hist[t]
        if wB == 0: continue
        wF = total_pixels - wB
        if wF == 0: break
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (total_sum - sumB) / wF
        varBetween = wB * wF * (mB - mF)**2
        if varBetween > varMax:
            varMax = varBetween
            thresh = t
    return thresh

def dialate(img, num_levels):
    for _ in range(num_levels):
        out = img.copy()
        for i in range(1, img.shape[0]-1):
            for j in range(1, img.shape[1]-1):
                if img[i,j] == 0:
                    if np.any(img[i-1:i+2, j-1:j+2] == 255):
                        out[i,j] = 255
        img = out
    return img

def erode(img, num_levels):
    for _ in range(num_levels):
        out = img.copy()
        for i in range(1, img.shape[0]-1):
            for j in range(1, img.shape[1]-1):
                if img[i,j] == 255:
                    if np.any(img[i-1:i+2, j-1:j+2] == 0):
                        out[i,j] = 0
        img = out
    return img

def connected_components(binary_img):
    rows, cols = binary_img.shape
    labels = np.zeros((rows, cols), dtype=int)
    label_counter = 1
    parent = {}
    def find(i):
        if parent[i] == i: return i
        parent[i] = find(parent[i])
        return parent[i]
    for r in range(1, rows):
        for c in range(1, cols):
            if binary_img[r, c] == 255:
                n, w = labels[r-1, c], labels[r, c-1]
                if n == 0 and w == 0:
                    labels[r, c] = label_counter
                    parent[label_counter] = label_counter
                    label_counter += 1
                elif n != 0 and w != 0:
                    labels[r, c] = min(n, w)
                    parent[find(max(n, w))] = find(min(n, w))
                else: labels[r, c] = max(n, w)
    for r in range(rows):
        for c in range(cols):
            if labels[r, c] > 0: labels[r, c] = find(labels[r, c])
    return labels

def analyze_oring(labels):
    unique = np.unique(labels[labels != 0])
    if len(unique) == 0: return "FAIL (Empty)", (0,0)
    large = [l for l in unique if np.sum(labels == l) > 100]
    if len(large) > 1: return "FAIL (Broken)", (0,0)
    coords = np.column_stack(np.where(labels == large[0]))
    centroid = coords.mean(axis=0)
    dists = np.sqrt(np.sum((coords - centroid)**2, axis=1))
    circ = np.std(dists) / np.mean(dists)
    status = "PASS" if circ < 0.10 else "FAIL (Deformed)"
    return status, (int(centroid[1]), int(centroid[0]))