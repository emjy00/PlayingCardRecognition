
from privacy import redact
import cv2
import numpy as np
import platform
import time
from pathlib import Path
from datetime import datetime

# ==================== CONFIGURATION ====================

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

MAX_RETRIES = 10
RETRY_DELAY = 3

# Gaussian blur kernel dimensions
BLUR_KERNEL = (5, 5)

# Initial Canny edge detection thresholds
LOW_THRESHOLD = 50
HIGH_THRESHOLD = 150

WINDOW_NAME = "Classical CV Pipeline"

# Minimum area required for a potential card
MIN_CONTOUR_AREA = 3000

# Maximum area as a fraction of the entire frame
# Helps reject contours surrounding almost the whole image
MAX_AREA_RATIO = 0.85

# Polygon approximation tolerance
EPSILON_RATIO = 0.02

# ==================== ROBUSTNESS TEST CONFIGURATION ====================

# Contour retrieval method
CONTOUR_MODE = cv2.RETR_EXTERNAL

# Enable or disable morphological closing
USE_MORPH_CLOSE = False

# Morphological closing kernel dimensions
MORPH_KERNEL_SIZE = (5, 5)

# Standard dimensions of each rectified card
CARD_WIDTH = 250
CARD_HEIGHT = 350

# ==================== SEGMENTATION CONFIGURATION ====================

SEGMENTATION_MODE = "canny"

BINARY_THRESHOLD = 150

# ==================== DASHBOARD CONFIGURATION ====================

# Dimensions of each dashboard panel
PANEL_WIDTH = 480
PANEL_HEIGHT = 270

# Height of the performance statistics section
STATUS_HEIGHT = 120

# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory for saving classical CV results
RESULTS_DIR = PROJECT_ROOT / "results" / "classical_cv"


# ==================== CAMERA INITIALIZATION ====================

def open_camera(camera_index=CAMERA_INDEX):
    """
    Initialize the camera with retry handling and
    platform-specific backend fallback.
    """

    os_name = platform.system()

    # Select a fallback backend based on the OS
    backends = {
        "Darwin": cv2.CAP_AVFOUNDATION,
        "Windows": cv2.CAP_DSHOW,
        "Linux": cv2.CAP_V4L2
    }

    fallback = backends.get(os_name, cv2.CAP_ANY)

    for attempt in range(1, MAX_RETRIES + 1):

        print(f"Opening camera ({attempt}/{MAX_RETRIES})...")

        # Alternate between automatic and fallback backends
        backend = cv2.CAP_ANY if attempt % 2 else fallback

        cap = cv2.VideoCapture(camera_index, backend)

        if cap.isOpened():

            # Request 720p camera resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            print("Camera initialized successfully!")
            return cap

        # Release unsuccessful camera instances
        cap.release()

        print("Camera unavailable. Allow access if prompted.")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY)

    return None


# ==================== IMAGE PREPROCESSING ====================

def preprocess_frame(frame, low_threshold, high_threshold):
    """
    Apply classical CV preprocessing to a camera frame.

    Returns:
        gray: Grayscale image
        blurred: Gaussian-filtered image
        edges: Binary Canny edge map
    """

    # Step 1: Convert BGR image into grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Step 2: Reduce noise using Gaussian filtering
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # Step 3: Detect edges using the Canny algorithm
    edges = cv2.Canny(
        blurred,
        low_threshold,
        high_threshold
    )

    return gray, blurred, edges


# ==================== THRESHOLD SEGMENTATION ====================

def segment_card_regions(blurred, threshold):
    """
    Separate bright regions from darker regions
    using binary thresholding.
    """

    _, binary = cv2.threshold(
        blurred,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary


# ==================== CONTOUR DETECTION ====================

def detect_cards(edges, min_area=MIN_CONTOUR_AREA, max_ratio=MAX_AREA_RATIO,
                 epsilon_ratio=EPSILON_RATIO, close=USE_MORPH_CLOSE):
    """
    Detect potential playing cards from a binary edge map.

    Returns:
        card_corners: List of detected quadrilaterals.
        Each quadrilateral contains four (x, y) coordinates.
    """


    
    # Apply morphological closing only when enabled
    if close:

        kernel = np.ones(
            MORPH_KERNEL_SIZE,
            dtype=np.uint8
        )

        processed_edges = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1
        )

    else:

        # Use the original Canny edges directly
        processed_edges = edges.copy()

    # Retrieve contours using the configured method
    contours, hierarchy = cv2.findContours(
        processed_edges,
        CONTOUR_MODE,
        cv2.CHAIN_APPROX_SIMPLE
    )


    # Calculate the total area of the camera frame
    frame_area = edges.shape[0] * edges.shape[1]

    # Store the four corners of each potential card
    card_corners = []

    for contour in contours:

        # Calculate the area enclosed by the contour
        area = cv2.contourArea(contour)

        # Reject small contours such as noise and symbols
        if area < min_area:
            continue

        # Reject contours covering almost the entire frame
        if area > frame_area * max_ratio:
            continue

        # Calculate the perimeter of the closed contour
        perimeter = cv2.arcLength(contour, True)

        # Set the polygon approximation tolerance
        epsilon = epsilon_ratio * perimeter

        # Simplify the contour into a polygon
        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        # A potential playing card must have four corners
        if len(approx) != 4:
            continue

        # Reject concave or irregular quadrilaterals
        if not cv2.isContourConvex(approx):
            continue

        # Convert from shape (4, 1, 2) to (4, 2)
        corners = approx.reshape(4, 2)

        # Save the four corner coordinates
        card_corners.append(corners)

    return card_corners



# ==================== CONTOUR DEBUGGING ====================

def debug_contours(frame, edges):
    """
    Visualize significant contours and explain why
    they are accepted or rejected.
    """

    output = frame.copy()

    
    # Use the same configuration as detect_cards()
    if USE_MORPH_CLOSE:

        kernel = np.ones(
            MORPH_KERNEL_SIZE,
            dtype=np.uint8
        )

        processed_edges = cv2.morphologyEx(
            edges,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1
        )

    else:

        processed_edges = edges.copy()

    # Display the actual input to contour detection
    cv2.imshow("Contour Input", processed_edges)

    # Use the configured contour retrieval method
    contours, _ = cv2.findContours(
        processed_edges,
        CONTOUR_MODE,
        cv2.CHAIN_APPROX_SIMPLE
    )


    frame_area = edges.shape[0] * edges.shape[1]

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore tiny contours to avoid visual clutter
        if area < 1000:
            continue

        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour,
            EPSILON_RATIO * perimeter,
            True
        )

        vertices = len(approx)
        convex = cv2.isContourConvex(approx)

        # Determine the rejection reason
        if area < MIN_CONTOUR_AREA:
            color = (255, 0, 0)
            reason = "Small area"

        elif area > frame_area * MAX_AREA_RATIO:
            color = (255, 0, 0)
            reason = "Large area"

        elif vertices != 4:
            color = (0, 0, 255)
            reason = f"{vertices} vertices"

        elif not convex:
            color = (0, 255, 255)
            reason = "Not convex"

        else:
            color = (0, 255, 0)
            reason = "Accepted"

        # Draw the approximated polygon
        cv2.drawContours(
            output,
            [approx],
            -1,
            color,
            2
        )

        # Find the bounding rectangle for label placement
        x, y, w, h = cv2.boundingRect(approx)

        # Display area and rejection reason
        label = f"A:{int(area)} | {reason}"

        cv2.putText(
            output,
            label,
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    return output

# ==================== CORNER ORDERING ====================

def order_corners(corners):
    """
    Arrange four corner points in consistent cyclic order.

    The shorter pair of opposite edges is mapped to the
    card's width and the longer pair to its height.

    Returns:
        Four ordered points as a float32 NumPy array.
    """

    # Convert coordinates to floating-point values
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)

    # Calculate the center of the quadrilateral
    center = np.mean(points, axis=0)

    # Calculate the angle of each corner around the center
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    # Arrange points in clockwise image-coordinate order
    points = points[np.argsort(angles)]

    # Choose a consistent starting corner
    start = np.argmin(np.sum(points, axis=1))

    points = np.roll(points, -start, axis=0)

    # Estimate the lengths of the first pair of opposite sides
    width = (
        np.linalg.norm(points[1] - points[0])
        + np.linalg.norm(points[2] - points[3])
    ) / 2

    # Estimate the lengths of the other pair of opposite sides
    height = (
        np.linalg.norm(points[2] - points[1])
        + np.linalg.norm(points[3] - points[0])
    ) / 2

    # If the card is sideways, rotate the corner ordering
    # so the shorter side maps to the output width
    if width > height:
        points = np.roll(points, -1, axis=0)

    return points.astype(np.float32)



# ==================== HOMOGRAPHY ====================

def rectify_card(frame, corners, width=CARD_WIDTH, height=CARD_HEIGHT):
    """
    Apply perspective correction to an individual card.

    Parameters:
        frame: Original BGR camera frame.
        corners: Four detected card corner coordinates.

    Returns:
        warped_card: Perspective-corrected color image.
        H: 3x3 homography transformation matrix.
    """

    # Arrange the four detected source points
    source = order_corners(corners)

    # Define the four corners of the destination rectangle
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Calculate the 3x3 homography matrix that maps
    # the detected card onto the destination rectangle
    H = cv2.getPerspectiveTransform(
        source,
        destination
    )

    # Apply perspective correction to the original
    # color frame, not the grayscale or Canny image
    warped_card = cv2.warpPerspective(
        frame,
        H,
        (width, height)
    )

    return warped_card, H


# ==================== CARD EXTRACTION ====================

def extract_cards(frame, card_corners):
    """
    Extract and rectify every detected card candidate.

    Returns:
        A list containing the rectified image, original
        corner coordinates and homography for each card.
    """

    extracted_cards = []

    for corners in card_corners:

        # Apply perspective correction
        warped_card, H = rectify_card(frame, corners)

        # Preserve the original coordinates so we can
        # later draw YOLO predictions on the camera frame
        extracted_cards.append({
            "image": warped_card,
            "corners": corners,
            "homography": H
        })

    return extracted_cards


# ==================== CARD VISUALIZATION ====================

def draw_detected_cards(frame, card_corners):
    """
    Draw detected card boundaries and corner points
    on a copy of the original color frame.
    """

    # Preserve the original frame for homography later
    output = frame.copy()

    # Process every detected card candidate
    for index, corners in enumerate(card_corners, start=1):

        # Draw the four-sided card boundary in green
        cv2.polylines(
            output,
            [corners],
            isClosed=True,
            color=(0, 255, 0),
            thickness=3
        )

        # Draw each corner as a red circle
        for x, y in corners:

            cv2.circle(
                output,
                (int(x), int(y)),
                radius=6,
                color=(0, 0, 255),
                thickness=-1
            )

        # Calculate the approximate center of the card
        center = np.mean(corners, axis=0).astype(int)

        # Display a temporary card identifier
        cv2.putText(
            output,
            f"Card {index}",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Display the total number of card candidates
    cv2.putText(
        output,
        f"Candidates: {len(card_corners)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    return output



def fit_panel(image, label):
    """
    Resize an image to fit inside a dashboard panel
    while preserving its original aspect ratio.
    """

    # Convert grayscale images into three-channel BGR images
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Reserve space at the top for the panel title
    label_height = 30
    available_height = PANEL_HEIGHT - label_height

    height, width = image.shape[:2]

    # Calculate a scaling factor that prevents distortion
    scale = min(
        PANEL_WIDTH / width,
        available_height / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    # Resize the image for visualization only
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create a blank black panel
    panel = np.zeros(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    # Calculate offsets to center the image
    x = (PANEL_WIDTH - new_width) // 2
    y = label_height + (available_height - new_height) // 2

    # Insert the resized image into the panel
    panel[y:y + new_height, x:x + new_width] = resized

    # Draw the panel title
    cv2.putText(
        panel,
        label,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        1
    )

    return panel


def create_dashboard(
    frame,
    gray,
    blurred,
    edges,
    detected_frame,
    card_panel,
    card_count,
    low,
    high,
    timings,
    fps
):
    """
    Combine all six classical CV stages and performance
    statistics into a single dashboard.
    """

    # Create equally sized visualization panels
    original_view = fit_panel(frame, "1. Original")
    gray_view = fit_panel(gray, "2. Grayscale")
    blur_view = fit_panel(blurred, "3. Gaussian Blur")
    edge_view = fit_panel(edges, "4. Canny Edges")

    detected_view = fit_panel(
        detected_frame, "5. Detected Cards"
    )

    rectified_view = fit_panel(
        card_panel, "6. Rectified Cards"
    )

    # Combine three panels horizontally
    top_row = np.hstack((
        original_view,
        gray_view,
        blur_view
    ))

    bottom_row = np.hstack((
        edge_view,
        detected_view,
        rectified_view
    ))

    # Create a section for performance statistics
    status = np.full(
        (STATUS_HEIGHT, PANEL_WIDTH * 3, 3),
        30,
        dtype=np.uint8
    )

    # Each entry contains the text and its display position
    statistics = [
        (f"Candidates: {card_count}", (15, 30)),
        (f"FPS: {fps:.1f}", (495, 30)),
        (f"CV Total: {timings['total']:.2f} ms", (975, 30)),

        (f"Preprocessing: {timings['preprocessing']:.2f} ms", (15, 65)),
        (f"Contours: {timings['contours']:.2f} ms", (495, 65)),
        (f"Homography: {timings['homography']:.2f} ms", (975, 65)),

        (f"Canny: {low} / {high}", (15, 100)),
        ("S: Save results", (495, 100)),
        ("Q: Exit", (975, 100))
    ]

    # Draw each performance statistic
    for text, position in statistics:

        cv2.putText(
            status,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2
        )

    # Stack both image rows and the statistics section
    dashboard = np.vstack((
        top_row,
        bottom_row,
        status
    ))

    return dashboard


# ==================== RECTIFIED CARD DISPLAY ====================

def create_card_panel(extracted_cards):
    """
    Display up to three rectified cards side by side.
    """

    # Maximum number of cards displayed in the preview
    max_cards = 3

    # Space for the card label
    label_height = 40

    # Create a blank panel for three cards
    panel = np.zeros(
        (
            CARD_HEIGHT + label_height,
            CARD_WIDTH * max_cards,
            3
        ),
        dtype=np.uint8
    )

    # Display each extracted card
    for index, card in enumerate(extracted_cards[:max_cards]):

        # Calculate horizontal position within the panel
        x = index * CARD_WIDTH

        # Insert the rectified color image into the panel
        panel[
            label_height:label_height + CARD_HEIGHT,
            x:x + CARD_WIDTH
        ] = card["image"]

        # Display the card candidate number
        cv2.putText(
            panel,
            f"Card {index + 1}",
            (x + 10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display a message when no cards are detected
    if not extracted_cards:
        cv2.putText(
            panel,
            "No cards detected",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

    return panel

# ==================== TRACKBAR CALLBACK ====================

def nothing(value):
    """
    OpenCV requires a callback for each trackbar.
    We read the actual values inside our capture loop.
    """
    pass



# ==================== SAVE EXPERIMENT RESULTS ====================

def save_results(
    frame,
    gray,
    blurred,
    edges,
    detected_frame,
    extracted_cards,
    dashboard
):
    """
    Save all classical CV processing stages and individual
    rectified cards for debugging and documentation.
    """

    # Generate a unique timestamp for each capture
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # Create a separate directory for this capture
    capture_dir = RESULTS_DIR / timestamp

    capture_dir.mkdir(parents=True, exist_ok=True)

    # Store the processing stages and their filenames
    images = {
        "01_original.png": frame,
        "02_grayscale.png": gray,
        "03_gaussian_blur.png": blurred,
        "04_canny_edges.png": edges,
        "05_detected_cards.png": detected_frame,
        "06_dashboard.png": dashboard
    }

    # Add every extracted card to the images dictionary
    for index, card in enumerate(extracted_cards, start=1):

        filename = f"rectified_card_{index:02d}.png"

        images[filename] = card["image"]

    # Track whether all images were saved successfully
    failed_files = []

    # Save each image to disk
    for filename, image in images.items():

        file_path = capture_dir / filename

        success = cv2.imwrite(str(file_path), image)

        if not success:
            failed_files.append(filename)

    # Report the saving result
    if failed_files:
        print(f"Failed to save: {failed_files}")
    else:
        print(f"Saved {len(images)} images successfully.")

    print(f"Results directory: {capture_dir.name}")


# ==================== MAIN PROGRAM ====================

def main():

    cap = None

    try:

        # Initialize the camera
        cap = open_camera()

        if cap is None:
            print("Could not open camera. Check permissions.")
            return

        # Create a single resizable dashboard window
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        cv2.resizeWindow(WINDOW_NAME, 1440, 660)

        # Create sliders for Canny edge detection
        cv2.createTrackbar(
            "Low Threshold",
            WINDOW_NAME,
            LOW_THRESHOLD,
            255,
            nothing
        )

        cv2.createTrackbar(
            "High Threshold",
            WINDOW_NAME,
            HIGH_THRESHOLD,
            255,
            nothing
        )

        cv2.createTrackbar(
            "Binary Threshold",
            WINDOW_NAME,
            BINARY_THRESHOLD,
            255,
            nothing
        )

        print("Classical CV pipeline started.")
        print("Press 's' to save results.")
        print("Press 'q' to exit.")

        # Store recent frame intervals for stable FPS
        frame_intervals = []

        previous_frame_time = None

        while True:

            # ==================== FPS MEASUREMENT ====================

            current_frame_time = time.perf_counter()

            if previous_frame_time is not None:

                # Time between consecutive loop iterations
                interval = current_frame_time - previous_frame_time

                frame_intervals.append(interval)

                # Keep only the latest 30 measurements
                frame_intervals = frame_intervals[-30:]

            previous_frame_time = current_frame_time

            # Calculate average FPS over recent frames
            fps = (
                1 / np.mean(frame_intervals)
                if frame_intervals else 0
            )

            # ==================== CAMERA CAPTURE ====================

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Failed to capture frame.")
                break

            # Read the current Canny threshold values
            low = cv2.getTrackbarPos(
                "Low Threshold", WINDOW_NAME
            )

            high = cv2.getTrackbarPos(
                "High Threshold", WINDOW_NAME
            )

            # Ensure valid threshold ordering
            high = max(low, high)

           # ==================== PREPROCESSING ====================

            # Start measuring classical CV processing time
            cv_start = time.perf_counter()

            gray, blurred, edges = preprocess_frame(
                frame, low, high
            )

            # Read the binary threshold slider
            threshold = cv2.getTrackbarPos(
                "Binary Threshold",
                WINDOW_NAME
            )

            # Generate the binary segmentation mask
            binary = segment_card_regions(
                blurred, threshold
            )

            # Select the input for contour detection
            if SEGMENTATION_MODE == "threshold":
                contour_input = binary
            else:
                contour_input = edges

            preprocessing_end = time.perf_counter()

            # ==================== CONTOUR DETECTION ====================

            # Detect potential cards and extract their corners
            card_corners = detect_cards(contour_input)

            contours_end = time.perf_counter()

            # ==================== HOMOGRAPHY ====================

            extracted_cards = extract_cards(
                frame, card_corners
            )

            homography_end = time.perf_counter()

            # ==================== CONTOUR DEBUGGING ====================

            # debug_frame = debug_contours(frame, contour_input)

            # cv2.imshow("Contour Debugging", debug_frame)

            # ==================== PERFORMANCE STATISTICS ====================

            # Convert execution times from seconds to milliseconds
            timings = {
                "preprocessing": (
                    preprocessing_end - cv_start
                ) * 1000,

                "contours": (
                    contours_end - preprocessing_end
                ) * 1000,

                "homography": (
                    homography_end - contours_end
                ) * 1000,

                "total": (
                    homography_end - cv_start
                ) * 1000
            }

            # ==================== VISUALIZATION ====================

            # Draw detected card boundaries and corner points
            detected_frame = draw_detected_cards(
                frame, card_corners
            )

            # Create a preview of the rectified cards
            card_panel = create_card_panel(extracted_cards)

            # Combine all six processing stages
            dashboard = create_dashboard(
                frame,
                gray,
                blurred,
                edges,
                detected_frame,
                card_panel,
                len(extracted_cards),
                low,
                high,
                timings,
                fps
            )

            # Display everything in a single window
            cv2.imshow(WINDOW_NAME, dashboard)

            # ==================== KEYBOARD CONTROLS ====================

            key = cv2.waitKey(1) & 0xFF

            # Exit when the user presses 'q'
            if key == ord("q"):
                break

            # Save the current processing stages when 's' is pressed
            elif key == ord("s"):

                save_results(
                    frame,
                    gray,
                    blurred,
                    edges,
                    detected_frame,
                    extracted_cards,
                    dashboard
                )

                # Reset FPS measurements so disk-saving time
                # does not distort the subsequent FPS estimate
                frame_intervals.clear()
                previous_frame_time = None

    # ==================== EXCEPTION HANDLING ====================

    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")

    except cv2.error as error:
        print(f"OpenCV error: {redact(error)}")

    except OSError as error:
        print(f"File system error: {redact(error)}")

    # ==================== RESOURCE CLEANUP ====================

    finally:

        # Release the camera
        if cap is not None:
            cap.release()

        # Close all OpenCV windows
        cv2.destroyAllWindows()

        print("Camera resources released.")


# Execute main only when this file is run directly
if __name__ == "__main__":
    main()



