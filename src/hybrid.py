
# ==================== IMPORTS ====================

from __future__ import annotations

from privacy import redact
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Import our previously implemented classical CV functions
import classical_cv as classical
from classical_cv import (
    open_camera,
    preprocess_frame,
    detect_cards,
    extract_cards,
    fit_panel,
    PANEL_WIDTH,
    PANEL_HEIGHT,
    STATUS_HEIGHT,
)


# ==================== CONFIGURATION ====================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "hybrid"

CONFIDENCE_THRESHOLD = 0.5

IMAGE_SIZE = 640

# A single crop fills the input. Keep its rank and suit close to webcam scale.
CARD_IMAGE_SIZE = 320

DEVICE = "cpu"

CARD_BORDER = 20  # Pixels of padding around the rectified card

TEST_IMAGE_PATH = (
    PROJECT_ROOT
    / "results"
    / "classical_cv"
    / "20261226_171631_229498"
    / "rectified_card_02.png"
)

# ==================== CAMERA CONFIGURATION ====================

CAMERA_INDEX = 0

CANNY_LOW = 50
CANNY_HIGH = 150

WINDOW_NAME = "Hybrid Playing Card Recognition"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, ORANGE, RED = (0, 255, 0), (0, 165, 255), (0, 0, 255)  # BGR

# ==================== MODEL LOADING ====================

def load_model():

    # Load the pretrained YOLO weights
    model = YOLO(str(MODEL_PATH))

    print("YOLO model loaded successfully.")

    print(f"Number of classes: {len(model.names)}")

    return model

# ==================== CARD PREPARATION ====================

def prepare_card(card_image):
    """
    Add padding around the rectified card
    before passing it to YOLO.
    """

    padded_card = cv2.copyMakeBorder(
        card_image,
        CARD_BORDER,
        CARD_BORDER,
        CARD_BORDER,
        CARD_BORDER,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    return padded_card

# ==================== YOLO INFERENCE ====================

def recognize_card(model, card_image):
    """
    Perform YOLO inference on a single rectified card.
    """

    # Add padding around the card
    prepared_card = prepare_card(card_image)

    # Start measuring inference time
    start_time = time.perf_counter()

    # Perform object detection
    results = model.predict(
        source=prepared_card,
        imgsz=CARD_IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        verbose=False
    )

    # Calculate inference time in milliseconds
    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    # We passed one image, so we receive one result
    result = results[0]

    return result, inference_time


# ==================== PREDICTION SELECTION ====================

def select_best_prediction(result):
    """
    Select the highest-confidence prediction
    for a single rectified playing card.
    """

    # Handle cases where YOLO detects nothing
    if len(result.boxes) == 0:
        return {
            "label": "Unknown",
            "confidence": 0.0,
            "recognized": False
        }

    # Find the index of the highest-confidence detection
    best_index = int(result.boxes.conf.argmax().item())

    # Retrieve the corresponding bounding box
    best_box = result.boxes[best_index]

    # Extract class ID and confidence
    class_id = int(best_box.cls.item())
    confidence = float(best_box.conf.item())

    # Convert the class ID into a card label
    label = result.names[class_id]

    return {
        "label": label,
        "confidence": confidence,
        "recognized": True
    }

# ==================== LIVE CARD PREDICTIONS ====================

def predict_cards(model, card_corners, extracted_cards):
    """Return one prediction per detected boundary and total YOLO time in ms."""

    # extract_cards stores the original (4, 2) coordinates with each crop.
    # Match by the four points, even if crops or vertices arrive out of order.
    def corner_key(corners):
        return frozenset(map(tuple, corners))

    images = {
        corner_key(card["corners"]): card["image"]
        for card in extracted_cards
    }

    predictions = []
    total_inference_time = 0.0

    for corners in card_corners:
        image = images.get(corner_key(corners))
        result, inference_time = None, 0.0
        if image is None or image.size == 0:
            # Keep a candidate visible even if rectification skipped it.
            image = None
            prediction = {"label": "Unknown", "confidence": 0.0, "recognized": False}
        else:
            result, inference_time = recognize_card(model, image)
            total_inference_time += inference_time
            prediction = select_best_prediction(result)

        # Keep the exact crop and result for display and saving, even if
        # extraction order changes. Plotting the result requires no inference.
        prediction.update(
            corners=corners, image=image, result=result, inference_ms=inference_time
        )
        predictions.append(prediction)

    return predictions, total_inference_time


def card_caption(prediction):
    """Use the same selected prediction in the frame, crops and saved files."""
    if prediction["recognized"]:
        return f"{prediction['label']} {prediction['confidence']:.1%}", GREEN
    return "Unknown", ORANGE


def draw_predictions(frame, predictions):
    """Annotate the full-resolution camera frame. Statistics go in the footer."""
    output = frame.copy()
    height, width = output.shape[:2]
    # Allow for the frame being reduced to a single dashboard panel.
    scale = max(0.65, min(width / PANEL_WIDTH, height / PANEL_HEIGHT) * 0.41)
    thickness = max(2, round(3 * scale))
    radius = max(5, round(7 * scale))

    # Draw all outlines first so a tilted edge cannot cross the label text.
    labels = []
    for prediction in predictions:
        corners = prediction["corners"]
        label, color = card_caption(prediction)
        cv2.polylines(output, [corners], True, color, thickness + 1, cv2.LINE_AA)
        labels.append((corners, label, color))

    # Reserve the red corner markers before placing text.
    occupied = []
    for corners, _, _ in labels:
        for cx, cy in corners:
            cx, cy = int(cx), int(cy)
            cv2.circle(output, (cx, cy), radius, RED, -1, cv2.LINE_AA)
            occupied.append((cx - radius, cy - radius, cx + radius, cy + radius))

    for corners, label, color in labels:
        # Prefer the space above the card. Fall back to the card center if
        # the label would be clipped or obscure an existing annotation.
        x, y, card_width, card_height = cv2.boundingRect(corners)
        (w, h), baseline = cv2.getTextSize(label, FONT, scale, thickness)
        box_width, box_height = w + 16, h + baseline + 10
        left = max(0, min(x + (card_width - box_width) // 2, width - box_width))
        top = y - box_height - radius - 3
        if top < 0 or any(
            left < right and left + box_width > x0 and
            top < bottom and top + box_height > y0
            for x0, y0, right, bottom in occupied
        ):
            top = y + (card_height - box_height) // 2
        top = max(0, min(top, height - box_height))
        occupied.append((left, top, left + box_width, top + box_height))

        cv2.rectangle(output, (left, top), (left + box_width, top + box_height), color, -1)
        cv2.putText(output, label, (left + 8, top + h + 5),
                    FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return output


# ==================== STATIC IMAGE TEST ====================

def test_static_image():

    print("Hybrid Playing Card Recognition")

    # Verify model weights
    if not MODEL_PATH.exists():
        print("Model weights not found.")
        return

    # Load the pretrained YOLO model
    model = load_model()

    original_image_path = TEST_IMAGE_PATH.parent / "01_original.png"

    original_image = cv2.imread(str(original_image_path))

    if original_image is not None:

        original_result = model.predict(
            source=original_image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device=DEVICE,
            verbose=False
        )[0]

        cv2.imshow(
            "YOLO on Original Image",
            original_result.plot()
        )

    else:
        print("Original image not found.")

    # Load a previously rectified card
    card_image = cv2.imread(str(TEST_IMAGE_PATH))

    if card_image is None:
        print("Could not load test image.")
        print(TEST_IMAGE_PATH.name)
        return

    print(f"Card image shape: {card_image.shape}")

    # Perform YOLO inference
    result, inference_time = recognize_card(
        model, card_image
    )

    # Select one final prediction for this card
    prediction = select_best_prediction(result)

    print("\n===== FINAL PREDICTION =====")

    print(f"Card: {prediction['label']}")

    print(f"Confidence: {prediction['confidence']:.2%}")

    print(f"Recognized: {prediction['recognized']}")

    print(f"Inference time: {inference_time:.2f} ms")

    print(f"Detections: {len(result.boxes)}")

    # Print each detection
    for box in result.boxes:

        class_id = int(box.cls.item())

        confidence = float(box.conf.item())

        class_name = model.names[class_id]

        print(
            f"Card: {class_name} | "
            f"Confidence: {confidence:.2%}"
        )

    # Draw YOLO predictions
    annotated_image = result.plot()

    # Display original rectified card
    cv2.imshow("Rectified Card", card_image)

    # Display YOLO predictions
    cv2.imshow("YOLO Recognition", annotated_image)

    # Wait until a key is pressed
    cv2.waitKey(0)

    cv2.destroyAllWindows()


# ==================== ONE CAPTURED FRAME ====================

@dataclass
class HybridFrame:
    """All inputs to the dashboard and the save operation for one camera read."""

    captured_at: datetime
    original: np.ndarray
    gray: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray
    annotated: np.ndarray
    predictions: list
    timings_ms: dict
    low: int
    high: int
    fps: float | None

    @property
    def recognized(self):
        return sum(card["recognized"] for card in self.predictions)


def process_frame(model, frame, low, high, fps=None):
    """Run the existing CV and YOLO pipeline exactly once for this frame."""
    captured_at = datetime.now().astimezone()
    high = max(low, high)

    start = time.perf_counter()
    gray, blurred, edges = preprocess_frame(frame, low, high)
    preprocessed = time.perf_counter()
    corners = detect_cards(edges)
    detected = time.perf_counter()
    crops = extract_cards(frame, corners)
    rectified = time.perf_counter()
    predictions, yolo_ms = predict_cards(model, corners, crops)
    finished = time.perf_counter()

    # Measure elapsed intervals directly. CV total includes its three stages.
    # Frame processing also includes padding, matching and prediction selection.
    # Capture, rendering, GUI event handling and file I/O are outside this timer.
    timings = {
        "preprocessing": (preprocessed - start) * 1000,
        "contours": (detected - preprocessed) * 1000,
        "homography": (rectified - detected) * 1000,
        "classical_cv_total": (rectified - start) * 1000,
        "yolo_total": yolo_ms,
        "frame_processing": (finished - start) * 1000,
    }

    return HybridFrame(
        captured_at=captured_at, original=frame, gray=gray, blurred=blurred,
        edges=edges, annotated=draw_predictions(frame, predictions),
        predictions=predictions, timings_ms=timings, low=low, high=high, fps=fps
    )


# ==================== HYBRID DASHBOARD ====================

def create_card_panel(predictions):
    """Center up to three crops beneath their selected YOLO labels."""
    # fit_panel reserves the top 30 pixels for its numbered title.
    panel = np.zeros((PANEL_HEIGHT - 30, PANEL_WIDTH, 3), dtype=np.uint8)
    visible = [p for p in predictions if p["image"] is not None][:3]
    if not visible:
        message = "No crops available" if predictions else "No cards detected"
        (w, h), _ = cv2.getTextSize(message, FONT, 0.7, 1)
        cv2.putText(panel, message, ((PANEL_WIDTH - w) // 2, (len(panel) + h) // 2),
                    FONT, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
        return panel

    # Use the same spacing for one, two and three cards. Scale both axes
    # together so that the displayed rank and suit keep their proportions.
    slot = PANEL_WIDTH // 3
    offset = (PANEL_WIDTH - len(visible) * slot) // 2
    for index, card in enumerate(visible):
        center = offset + index * slot + slot // 2
        image = card["image"]
        height, width = image.shape[:2]
        scale = min((slot - 12) / width, (len(panel) - 36) / height)
        w, h = round(width * scale), round(height * scale)
        x, y = center - w // 2, 31
        panel[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)

        label, color = card_caption(card)
        (text_width, _), _ = cv2.getTextSize(label, FONT, 0.58, 2)
        cv2.putText(panel, label, (center - text_width // 2, 21),
                    FONT, 0.58, color, 2, cv2.LINE_AA)

    return panel


def create_dashboard(snapshot):
    """Reuse the classical dashboard's six fitted panels and dark footer."""
    top = np.hstack((
        fit_panel(snapshot.original, "1. Original"),
        fit_panel(snapshot.gray, "2. Grayscale"),
        fit_panel(snapshot.blurred, "3. Gaussian Blur"),
    ))
    bottom = np.hstack((
        fit_panel(snapshot.edges, "4. Canny Edges"),
        fit_panel(snapshot.annotated, "5. Hybrid Recognition"),
        fit_panel(create_card_panel(snapshot.predictions), "6. Rectified Cards + YOLO"),
    ))

    times = snapshot.timings_ms
    fps = "--" if snapshot.fps is None else f"{snapshot.fps:.1f}"
    columns = [
        (f"Candidates: {len(snapshot.predictions)}", f"Recognized: {snapshot.recognized}",
         f"Live FPS: {fps}"),
        (f"Preprocessing: {times['preprocessing']:.2f} ms",
         f"Contours: {times['contours']:.2f} ms",
         f"Homography: {times['homography']:.2f} ms"),
        (f"CV total: {times['classical_cv_total']:.2f} ms",
         f"YOLO total: {times['yolo_total']:.2f} ms",
         f"Frame processing: {times['frame_processing']:.2f} ms"),
        (f"Canny: {snapshot.low} / {snapshot.high}", "S: Save results", "Q: Exit"),
    ]

    footer = np.full((STATUS_HEIGHT, top.shape[1], 3), 30, dtype=np.uint8)
    for col, lines in enumerate(columns):
        x = col * top.shape[1] // len(columns)
        if col:
            cv2.line(footer, (x, 12), (x, STATUS_HEIGHT - 12), (70, 70, 70), 1)
        for row, text in enumerate(lines):
            cv2.putText(footer, text, (x + 16, 29 + row * 35),
                        FONT, 0.63, (220, 220, 220), 1, cv2.LINE_AA)

    return np.vstack((top, bottom, footer))


# ==================== SAVE EXPERIMENT RESULTS ====================

def save_results(snapshot, dashboard):
    """Save the displayed frame, including all crops beyond the preview limit."""
    timestamp = snapshot.captured_at.strftime("%Y%m%d_%H%M%S_%f")
    capture_dir = RESULTS_DIR / timestamp
    capture_dir.mkdir(parents=True, exist_ok=False)

    images = {
        "01_original.png": snapshot.original,
        "02_grayscale.png": snapshot.gray,
        "03_gaussian_blur.png": snapshot.blurred,
        "04_canny_edges.png": snapshot.edges,
        "05_hybrid_recognition.png": snapshot.annotated,
        "06_dashboard.png": dashboard,
    }

    cards = []
    for index, card in enumerate(snapshot.predictions, start=1):
        raw_name = annotated_name = None
        if card["image"] is not None:
            raw_name = f"rectified_card_{index:02d}.png"
            annotated_name = f"yolo_card_{index:02d}.png"
            images[raw_name] = card["image"]

            # YOLO boxes refer to the padded input. Plot on that same image,
            # then add the selected identity above it without covering symbols.
            plotted = card["result"].plot(labels=False, line_width=2)
            annotated = cv2.copyMakeBorder(
                plotted, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)
            )
            label, color = card_caption(card)
            cv2.putText(annotated, label, (10, 28), FONT, 0.75, color, 2, cv2.LINE_AA)
            images[annotated_name] = annotated

        cards.append({
            "candidate": index,
            "label": card["label"],
            "confidence": card["confidence"],
            "recognized": card["recognized"],
            "corners": card["corners"].tolist(),
            "inference_ms": card["inference_ms"],
            "rectified_image": raw_name,
            "yolo_image": annotated_name,
        })

    metadata = {
        "captured_at": snapshot.captured_at.isoformat(),
        "candidates": len(cards),
        "recognized": snapshot.recognized,
        "live_fps": snapshot.fps,
        "timings_ms": snapshot.timings_ms,
        "configuration": {
            "model": MODEL_PATH.name,
            "device": DEVICE,
            "card_image_size": CARD_IMAGE_SIZE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "card_border": CARD_BORDER,
            "camera_index": CAMERA_INDEX,
            "frame_width": snapshot.original.shape[1],
            "frame_height": snapshot.original.shape[0],
            "canny_low": snapshot.low,
            "canny_high": snapshot.high,
            "blur_kernel": classical.BLUR_KERNEL,
            "min_contour_area": classical.MIN_CONTOUR_AREA,
            "max_area_ratio": classical.MAX_AREA_RATIO,
            "epsilon_ratio": classical.EPSILON_RATIO,
            "contour_mode": classical.CONTOUR_MODE,
            "morph_close": classical.USE_MORPH_CLOSE,
            "morph_kernel_size": classical.MORPH_KERNEL_SIZE,
            "card_width": classical.CARD_WIDTH,
            "card_height": classical.CARD_HEIGHT,
        },
        "predictions": cards,
    }

    # Only write the metadata after every image has been saved successfully.
    for filename, image in images.items():
        if not cv2.imwrite(str(capture_dir / filename), image):
            raise OSError(f"Could not save {capture_dir / filename}")

    with (capture_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, allow_nan=False)

    return capture_dir


# ==================== LIVE HYBRID RECOGNITION ====================

def main():
    print("Starting live hybrid card recognition...")
    if not MODEL_PATH.exists():
        print("Model weights not found.")
        return

    model = load_model()
    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        print("Could not open camera.")
        return

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        # Start smaller than the saved dashboard to leave room for trackbars.
        cv2.resizeWindow(WINDOW_NAME, 1200, 550)
        cv2.createTrackbar("Low Threshold", WINDOW_NAME, CANNY_LOW, 255, classical.nothing)
        cv2.createTrackbar("High Threshold", WINDOW_NAME, CANNY_HIGH, 255, classical.nothing)
        print("Press S to save the displayed frame or Q to exit.")

        previous_capture = None
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Could not read camera frame.")
                break

            # Consecutive reads include capture, recognition, rendering and
            # GUI event handling. No averaging or temporal filtering is used.
            now = time.perf_counter()
            fps = None
            if previous_capture is not None:
                fps = 1.0 / max(now - previous_capture, 1e-9)
            previous_capture = now

            low = cv2.getTrackbarPos("Low Threshold", WINDOW_NAME)
            high = cv2.getTrackbarPos("High Threshold", WINDOW_NAME)
            snapshot = process_frame(model, frame, low, high, fps)
            dashboard = create_dashboard(snapshot)
            cv2.imshow(WINDOW_NAME, dashboard)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                # Save before the next camera read or trackbar update.
                try:
                    directory = save_results(snapshot, dashboard)
                    print(f"Results directory: {directory.name}")
                except (OSError, cv2.error) as error:
                    print(f"Could not save all results: {redact(error)}")
                # Discard the interval interrupted by disk writes.
                previous_capture = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Hybrid recognition stopped.")


if __name__ == "__main__":
    main()
