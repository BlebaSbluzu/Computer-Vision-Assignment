import cv2 as cv
import time
import numpy as np

# Process image without opencv
def threshold(thresh, img):
    for x in range(0, img.shape[0]):
        for y in range(0, img.shape[1]):
            if img[x,y] < thresh:
                img[x,y] = 255
            else:
                img[x,y] = 0
    return img

# Otsu method for thresholding (code adapted from lecture 2)
def otsu(img):
    hist = [0]*img.size
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            hist[img[i, j]] += 1

    total_pixels = img.shape[0] * img.shape[1]

    total_sum = 0
    for t in range(256):
        total_sum += t * hist[t]

    wBackground = 0
    wForeground = 0

    sumB = 0
    varMax = 0
    thresh = 0

    for t in range(256):
        wBackground += hist[t]
        if wBackground == 0: continue

        wForeground = total_pixels - wBackground
        if wForeground == 0: break

        sumB += t * hist[t]
        mBackground = sumB / wBackground
        mForeground = (total_sum - sumB) / wForeground

        varBetween = wBackground * wForeground * (mBackground - mForeground) * (mBackground - mForeground)
        if varBetween > varMax:
            varMax = varBetween
            thresh = t

    return thresh

# Dialate code (adapted from erode code)
def dialate(img, num_levels) :
    for level in range (num_levels):
        out = img.copy()
        neighbours = [(-1, -1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        for i in range(1, img.shape[0]-1):
            for j in range(1, img.shape[1]-1):
                if img[i,j] == 0:
                    toErode = False
                    for y,x in neighbours:
                        if img[i+y,j+x] == 255:
                            toErode = True
                    if toErode:
                        out [i,j] = 255
        img = out
    return out

# Erode code (adapted from lab 3)
def erode(img, num_levels) :
    for level in range (num_levels):
        out = img.copy()
        neighbours = [(-1, -1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        for i in range(1, img.shape[0]-1):
            for j in range(1, img.shape[1]-1):
                if img[i,j] == 255: 
                    toErode = False
                    for y,x in neighbours:
                        if img[i+y,j+x] == 0:
                            toErode = True
                    if toErode:
                        out [i,j] = 0
        img = out
    return out

def connected_components(binary_img):
    rows, cols = binary_img.shape
    labels = np.zeros((rows, cols), dtype=int)
    label_counter = 1
    parent = {}

    def find(i):
        if parent[i] == i: return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j: parent[root_i] = root_j

    # First Pass
    for r in range(1, rows):
        for c in range(1, cols):
            if binary_img[r, c] == 255:
                # Check neighbors (North and West)
                neighbors = []
                if labels[r-1, c] > 0: neighbors.append(labels[r-1, c])
                if labels[r, c-1] > 0: neighbors.append(labels[r, c-1])

                if not neighbors:
                    labels[r, c] = label_counter
                    parent[label_counter] = label_counter
                    label_counter += 1
                else:
                    min_label = min(neighbors)
                    labels[r, c] = min_label
                    for label in neighbors:
                        union(label, min_label)

    # Second Pass: Flatten labels
    for r in range(rows):
        for c in range(cols):
            if labels[r, c] > 0:
                labels[r, c] = find(labels[r, c])
    
    return labels