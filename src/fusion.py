"""Combine two orientations and card-region evidence for a single deck."""
import cv2
import numpy as np


def ink_weight(frame, bounds, label):
    """Compare dark ink to nearby paper to compensate for tinted lighting."""
    x, y, right, bottom = (max(0, round(v)) for v in bounds)
    pixels = frame[y:bottom, x:right].reshape(-1, 3).astype(np.float32)
    if len(pixels) < 12:
        return 1.
    green = pixels[:, 1]
    low, high = np.percentile(green, [20, 70])
    if high-low < 30:
        return 1.
    dark = pixels[green <= low].mean(axis=0)
    paper = pixels[green >= high].mean(axis=0)
    normalized = dark / np.maximum(paper, 1)
    red = normalized[2] - normalized[1]
    mismatch = red < .11 if label[-1] in "HD" else red > .23
    return .4 if mismatch else 1.


def gather(result, frame, inverse=None, check_color=True):
    best = {}
    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        score = box.conf.item()
        x, y, r, b = box.xyxy[0].tolist()
        if check_color:
            score *= ink_weight(frame, (x,y,r,b), label)
        if label in best and best[label][0] >= score:
            continue
        points = np.float32([[x,y], [r,y], [r,b], [x,b]])
        if inverse is not None:
            points = cv2.perspectiveTransform(points[None], inverse)[0]
        best[label] = score, points
    return best


CROP_WEIGHT = .30


def rank_views(direct, sideways, local, confidence):
    """Return the current ranking and whether another crop could change the set."""
    ranked = []
    upper = {}
    for label in sorted(direct.keys() | sideways.keys() | local.keys()):
        votes = [view.get(label, (0., None)) for view in (direct, sideways, local)]
        a, b, c = [vote[0] for vote in votes]
        base = .55*max(a,b) + .30*min(a,b)
        score = min(1., base + CROP_WEIGHT*c)
        upper[label] = min(1., base + CROP_WEIGHT)
        if score >= confidence:
            points = max(votes, key=lambda pair: pair[0])[1]
            ranked.append((label, score, points))
    top = sorted(ranked, key=lambda item: -item[1])[:3]
    # Crop votes take a maximum, never a sum. A new identity can earn at
    # most CROP_WEIGHT. Keep evaluating ties to preserve label ordering.
    for label, _, _ in top:
        del upper[label]
    challenger = max(CROP_WEIGHT, max(upper.values(), default=0.))
    stable = challenger < confidence or (len(top) == 3 and challenger < top[-1][1])
    return top, stable


def combine(frame, crops, predict, confidence, exhaustive=False, pair_predict=None):
    # Keep weak evidence available for cross-view agreement. Apply the user
    # threshold to the combined score, which is not a calibrated probability.
    def detect(view):
        return predict(view, min(.2, confidence))

    rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if pair_predict and frame.shape == rotated.shape:
        first, second = pair_predict([frame, rotated], min(.2, confidence))
    else:
        first, second = detect(frame), detect(rotated)
    direct = gather(first, frame)
    restore = np.float32([[0,1,0], [-1,0,frame.shape[0]-1], [0,0,1]])
    sideways = gather(second, rotated, restore)
    local = {}
    ranked, stable = rank_views(direct, sideways, local, confidence)
    if stable and not exhaustive:
        return ranked
    for image, inverse in crops:
        for label, pair in gather(detect(image), image, inverse, False).items():
            if label not in local or pair[0] > local[label][0]:
                local[label] = pair

        ranked, stable = rank_views(direct, sideways, local, confidence)
        if stable and not exhaustive:
            break
    return ranked
