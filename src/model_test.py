
from ultralytics import YOLO
from pathlib import Path

# Construct the model path relative to the project root
# This works regardless of the current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

# Check whether the checkpoint exists
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH.name}")

# Load the pretrained YOLO model and its learned weights
model = YOLO(str(MODEL_PATH))

# Display information about the neural network architecture
model.info()

# Retrieve the classes the model was trained to recognize
class_names = model.names

# Display the total number of classes
print(f"\nNumber of classes: {len(class_names)}")

# Display each class ID and its corresponding name
print("\nRecognized classes:")

for class_id, class_name in class_names.items():
    print(f"{class_id}: {class_name}")
