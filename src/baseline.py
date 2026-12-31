
from privacy import redact
import cv2
import time
from ultralytics import YOLO
from pathlib import Path

# ==================== CONFIGURATION ====================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Minimum confidence required to accept a detection
CONFIDENCE_THRESHOLD = 0.5

# YOLO inference input size
IMAGE_SIZE = 640

# Use CPU inference as specified in our project proposal
DEVICE = "cpu"

# Locate the pretrained model relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

# ==================== LOAD MODEL ====================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH.name}")

print("Loading pretrained YOLO model...")

# Load the model architecture and trained weights
model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# ==================== INITIALIZE CAMERA ====================

# Let OpenCV automatically select the camera backend
cap = cv2.VideoCapture(CAMERA_INDEX)

try:

    # Verify that the camera opened successfully
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    # Request 720p camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("Starting baseline YOLO inference...")
    print("Press 'q' to exit.")

    # ==================== INFERENCE LOOP ====================

    while True:

        # Start measuring the frame processing time
        start_time = time.perf_counter()

        # Capture a frame from the camera
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Failed to capture frame.")
            break

        # Pass the original camera frame directly to YOLO
        # No classical CV preprocessing is applied
        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )

        # Since we passed one image, retrieve its result
        result = results[0]

        # Draw bounding boxes, class labels and confidence
        # scores on a copy of the original frame
        annotated_frame = result.plot()

        # Calculate elapsed processing time in seconds
        elapsed_time = time.perf_counter() - start_time

        # Estimate instantaneous frames per second
        fps = 1 / elapsed_time if elapsed_time > 0 else 0

        # Display FPS on the annotated frame
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display processing time in milliseconds
        cv2.putText(
            annotated_frame,
            f"Time: {elapsed_time * 1000:.1f} ms",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display the annotated camera feed
        cv2.imshow("Baseline YOLO", annotated_frame)

        # Exit when the user presses 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# ==================== EXCEPTION HANDLING ====================

except KeyboardInterrupt:
    print("\nInference interrupted by user.")

except (cv2.error, RuntimeError) as error:
    print(f"Error: {redact(error)}")

# ==================== RESOURCE CLEANUP ====================

finally:

    # Release the camera
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print("Camera resources released.")
