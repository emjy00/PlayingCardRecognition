
from privacy import redact
import cv2
import time
import platform

# ==================== CONFIGURATION ====================

CAMERA_INDEX = 0       # Default camera
MAX_RETRIES = 10       # Maximum initialization attempts
RETRY_DELAY = 3        # Seconds between attempts
FRAME_WIDTH = 1280     # Requested frame width
FRAME_HEIGHT = 720     # Requested frame height

# ==================== CAMERA BACKEND ====================

# Detect the operating system
os_name = platform.system()

print(f"Operating system: {os_name}")

# Select a platform-specific fallback backend
if os_name == "Darwin":
    # macOS: Apple's native camera framework
    FALLBACK_BACKEND = cv2.CAP_AVFOUNDATION

elif os_name == "Windows":
    # Windows: DirectShow
    FALLBACK_BACKEND = cv2.CAP_DSHOW

elif os_name == "Linux":
    # Linux: Video4Linux2
    FALLBACK_BACKEND = cv2.CAP_V4L2

else:
    # Let OpenCV automatically select a backend
    FALLBACK_BACKEND = cv2.CAP_ANY

# Initialize the camera variable
cap = None

try:

    # ==================== INITIALIZATION ====================

    # Retry initialization if the camera is unavailable
    # or the user has not yet granted camera permission
    for attempt in range(1, MAX_RETRIES + 1):

        print(f"Opening camera (attempt {attempt}/{MAX_RETRIES})...")

        # Initially let OpenCV select the appropriate backend.
        # Use the platform-specific fallback on alternate attempts.
        if attempt % 2 == 1:
            backend = cv2.CAP_ANY
        else:
            backend = FALLBACK_BACKEND

        # Attempt to open the camera
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)

        # Check whether the camera opened successfully
        if cap.isOpened():
            print("Camera initialized successfully!")
            print(f"Camera backend: {cap.getBackendName()}")
            break

        # Release the failed camera instance before retrying
        cap.release()
        cap = None

        print("Camera unavailable. Allow camera access if prompted.")

        # Wait before retrying, giving the user time
        # to approve camera permissions
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY)

    # ==================== FAILURE HANDLING ====================

    # If all initialization attempts failed,
    # display troubleshooting instructions instead of crashing
    if cap is None:

        print("Could not open camera.")

        if os_name == "Darwin":
            print("Check System Settings > Privacy & Security > Camera.")

        elif os_name == "Windows":
            print("Check Settings > Privacy & Security > Camera.")

        elif os_name == "Linux":
            print("Check camera device availability and permissions.")

        print("Also check whether another application is using the camera.")

    else:

        # ==================== CAMERA SETTINGS ====================

        # Request a resolution of 1280x720 (720p)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        # Retrieve the actual resolution because the camera
        # may not support the requested resolution
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Camera resolution: {actual_width}x{actual_height}")
        print("Press 'q' to exit.")

        # ==================== CAPTURE LOOP ====================

        # A video is a continuous sequence of individual images.
        # This loop captures and displays those images one by one.
        while True:

            # Capture a single frame from the camera
            # ret: Boolean indicating successful capture
            # frame: Image represented as a NumPy array
            ret, frame = cap.read()

            # Stop if the camera fails to capture a valid frame
            if not ret or frame is None:
                print("Failed to capture frame.")
                break

            # Display the captured image in an OpenCV window
            cv2.imshow("Camera Test", frame)

            # Wait 1 millisecond for keyboard input
            # Exit the loop when the user presses 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Exit requested by user.")
                break

# ==================== EXCEPTION HANDLING ====================

# Handle Ctrl+C without displaying an unnecessary traceback
except KeyboardInterrupt:
    print("\nCamera test interrupted by user.")

# Handle OpenCV-specific errors
except cv2.error as error:
    print(f"OpenCV error: {redact(error)}")

# ==================== RESOURCE CLEANUP ====================

# The finally block executes regardless of whether
# the program finishes normally or encounters an exception
finally:

    # Release the camera so other applications can use it
    if cap is not None:
        cap.release()

    # Close all windows created by OpenCV
    cv2.destroyAllWindows()

    print("Camera resources released.")
