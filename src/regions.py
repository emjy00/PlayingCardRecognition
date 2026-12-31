"""Card face proposals and perspective-corrected crops with space for overlapping cards."""
import cv2
import numpy as np
import classical_cv as cv


def proposals(frame, edges, min_area=3000, max_percent=85, epsilon=20, close=0):
    h, w = edges.shape
    max_area = h*w*max_percent/100
    candidates = []

    def offer(points, fill):
        points = cv.order_corners(points)
        area = cv2.contourArea(points)
        if not min_area <= area <= max_area:
            return
        lengths = np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1)
        if min(lengths) < 10:
            return
        ratio = (lengths[0]+lengths[2]) / (lengths[1]+lengths[3])
        if not 1.05 <= ratio <= 2.1:
            return
        x, y, bw, bh = cv2.boundingRect(points)
        x, y = max(x, 0), max(y, 0)
        roi = frame[y:y+bh, x:x+bw]
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, points.astype(np.int32)-(x,y), 255)
        mean, std = cv2.meanStdDev(roi, mask=mask)
        if mean.mean() < 105 or std.max() < 16:
            return
        score = area**.5 * fill / (1 + 2*abs(ratio-1.45))
        candidates.append((score, points))

    for quad in cv.detect_cards(edges, min_area, max_percent/100, epsilon/1000, bool(close)):
        offer(quad, 1.)

    # Inside a card the paper is relatively flat even when tinted by illumination.
    # Multichannel local range finds boundaries missed by grayscale Canny.
    kernel = np.ones((3, 3), np.uint8)
    blue, green, red = cv2.split(cv2.morphologyEx(frame, cv2.MORPH_GRADIENT, kernel))
    spread = cv2.max(cv2.max(blue, green), red)
    bright = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 100
    for threshold in (8, 16, 26, 40):
        mask = ((spread < threshold) & bright).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area*.35 or area > max_area:
                continue
            rect = cv2.minAreaRect(contour)
            rw, rh = rect[1]
            if rw*rh < min_area or area < .38*rw*rh:
                continue
            offer(cv2.boxPoints(rect), area/(rw*rh))

    # A single contextual crop covers a fan of overlapping cards.
    selected = []
    for _, points in sorted(candidates, key=lambda pair: -pair[0]):
        center = points.mean(axis=0)
        if any(cv2.pointPolygonTest(prev, tuple(center), True) > -.28*np.sqrt(cv2.contourArea(prev))
               for prev in selected):
            continue
        selected.append(points)
        if len(selected) == 3:
            break
    return selected


def context_crop(frame, corners, width, border):
    height = width*7//5
    margin = width//2 + border
    dest = np.float32([[0,0], [width-1,0], [width-1,height-1], [0,height-1]]) + margin
    transform = cv2.getPerspectiveTransform(corners, dest)
    size = (width+2*margin, height+2*margin)
    image = cv2.warpPerspective(frame, transform, size, borderValue=(114,114,114))
    return image, cv2.getPerspectiveTransform(dest, corners)
