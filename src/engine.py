"""Common CPU recognition for the desktop and offline study."""
from hashlib import sha256
from time import perf_counter
from pathlib import Path
import cv2
import numpy as np
import classical_cv as cv
from regions import proposals, context_crop
from fusion import combine
from collect_dataset import DECK

from workspace import ROOT
MODEL = ROOT / "models/best.pt"
DIGEST = "3ac37516fc0fcc2b8aaa855ad5626dd783ff9d154b273d92699188b38059f84e"


def load():
    if not MODEL.exists() or sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Missing or unexpected models/best.pt. See README for the verified checkpoint.")
    from ultralytics import YOLO
    model = YOLO(str(MODEL))
    if len(model.names) != 52 or set(model.names.values()) != set(DECK):
        raise ValueError("The checkpoint labels do not match the collector's 52 cards.")
    return model


def prepare_previews(frame, result):
    """Complete optional diagnostic views only when displayed or saved."""
    options = result.pop("preview_options", None)
    if options is None:
        return
    low, high, crop, border, *limits = options
    if result["edges"] is None:
        result["edges"] = cv.preprocess_frame(frame, low, high)[2]
    corners = proposals(frame, result["edges"], *limits)
    for quad in corners[len(result["crops"]):]:
        result["crops"].append(context_crop(frame, quad, crop, border)[0])


def recognize(model, frame, mode, size=640, confidence=0.5, low=50, high=150,
              crop=250, border=20, min_area=3000, max_percent=85, epsilon=20,
              close=0, render=True, exhaustive=False):
    started = perf_counter()
    predictions, crops, shapes = {}, [], []
    edges = None
    unknown = 0
    inference = 0
    passes = 0
    preview_options = None

    def predict(image, threshold=confidence):
        nonlocal inference, passes
        passes += len(image) if isinstance(image,list) else 1
        tick = perf_counter()
        result = model.predict(image, imgsz=size, conf=threshold, device="cpu", verbose=False)
        inference += (perf_counter() - tick) * 1000
        return result if isinstance(image,list) else result[0]

    def record(label, score, points):
        predictions[label] = max(score, predictions.get(label, 0))
        shapes.append((points, f"{label}  {score:.0%}"))

    if mode == "Baseline":
        result = predict(frame)
        for box in result.boxes:
            x, y, r, b = box.xyxy[0].tolist()
            record(result.names[int(box.cls.item())], box.conf.item(),
                   [[x, y], [r, y], [r, b], [x, b]])
    elif mode == "Hybrid" and size == 640:
        def views():
            nonlocal edges
            _, _, edges = cv.preprocess_frame(frame, low, high)
            for corners in proposals(frame, edges, min_area, max_percent, epsilon, close):
                image, inverse = context_crop(frame, corners, crop, border)
                crops.append(image)
                yield image, inverse

        regions = views()
        pair = predict if getattr(model, 'batch', False) is True else None
        for label, score, points in combine(frame, regions, predict, confidence, exhaustive, pair):
            record(label, score, points)
        if render:
            preview_options = (low, high, crop, border, min_area, max_percent, epsilon, close)
    elif mode in ("Hybrid", "Geometry", "Crops only"):
        _, _, edges = cv.preprocess_frame(frame, low, high)
        regions = proposals(frame, edges, min_area, max_percent, epsilon, close)
        detections = {}
        for corners in regions:
            image, inverse = context_crop(frame, corners, crop, border)
            crops.append(image)
            if mode == "Geometry":
                shapes.append((corners, f"Region {len(crops)}"))
                continue
            result = predict(image)
            if not len(result.boxes):
                unknown += 1
                shapes.append((corners, "Unknown"))
            for box in result.boxes:
                label = result.names[int(box.cls.item())]
                score = box.conf.item()
                if label in detections and detections[label][0] >= score:
                    continue
                x, y, r, b = box.xyxy[0].tolist()
                points = np.float32([[[x,y], [r,y], [r,b], [x,b]]])
                detections[label] = score, cv2.perspectiveTransform(points, inverse)[0]
        for label, (score, points) in detections.items():
            record(label, score, points)
    elif mode == "Legacy":
        _, _, edges = cv.preprocess_frame(frame, low, high)
        for corners in cv.detect_cards(edges, min_area, max_percent/100, epsilon/1000, bool(close)):
            image, _ = cv.rectify_card(frame, corners, crop, crop * 7 // 5)
            crops.append(image)
            padded = cv2.copyMakeBorder(image, border, border, border, border,
                                        cv2.BORDER_CONSTANT, value=(114, 114, 114))
            result = predict(padded)
            if len(result.boxes):
                box = result.boxes[int(result.boxes.conf.argmax().item())]
                record(result.names[int(box.cls.item())], box.conf.item(), corners)
            else:
                unknown += 1
                shapes.append((corners, "Unknown"))
    else:
        raise ValueError(f"Unknown pipeline: {mode}")
    ms = (perf_counter() - started) * 1000
    output = None
    if render:
        output = frame.copy()
        for points, label in shapes:
            poly = np.asarray(points, np.int32).reshape(-1, 2)
            color = (177, 225, 62) if label != "Unknown" else (65, 165, 255)
            cv2.polylines(output, [poly], True, color, 3, cv2.LINE_AA)
            x, y = poly.min(axis=0)
            x, y = max(0, min(int(x), frame.shape[1]-155)), max(29, int(y))
            cv2.rectangle(output, (x, y-28), (x+151, y), color, -1)
            cv2.putText(output, label, (x+5, y-7), cv2.FONT_HERSHEY_SIMPLEX,
                        .62, (25, 21, 17), 2, cv2.LINE_AA)
    return dict(mode=mode, cards=predictions, unknown=unknown, ms=ms, inference=inference, passes=passes,
                image=output, edges=edges, crops=crops, preview_options=preview_options)
