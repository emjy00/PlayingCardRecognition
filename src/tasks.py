"""Background camera and inference jobs. The UI consumes only the latest frame."""
from privacy import redact
from time import perf_counter
from threading import Thread, Condition, Event
import cv2
from PySide6.QtCore import QThread, Signal
from classical_cv import open_camera
from engine import load, recognize
from evaluate import evaluate


class CameraFeed(Thread):
    """Capture continuously, retaining only the most recent complete frame."""
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.ready = Condition()
        self.stop_requested = Event()
        self.latest = None
        self.failure = None

    def run(self):
        try:
            while not self.stop_requested.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped delivering frames.")
                with self.ready:
                    self.latest = (perf_counter(), frame)
                    self.ready.notify()
        except Exception as exc:
            with self.ready:
                self.failure = exc
                self.ready.notify()
        finally:
            self.cap.release()

    def next_frame(self, previous):
        with self.ready:
            self.ready.wait_for(lambda: self.failure or self.latest is not previous, timeout=.2)
            if self.failure:
                raise self.failure
            return self.latest


class Task(QThread):
    status = Signal(str)
    error = Signal(str)
    report = Signal(str)

    def __init__(self, job, settings, camera=0, resolution="1280 × 720", mode="Hybrid",
                 size=640, path=None, split="pilot", model=None, partial=False, model_folder=None):
        super().__init__()
        self.job, self.settings, self.camera = job, settings, camera
        self.resolution, self.mode, self.size = resolution, mode, size
        self.path, self.split, self.model = path, split, model
        self.latest = None
        self.feed = None
        self.frames = 0
        self.partial = partial
        self.model_folder = model_folder
        self.fps = 0

    def run(self):
        cap = None
        try:
            if self.job == "study":
                path = evaluate(self.split, self.settings, self.status.emit, self.isInterruptionRequested,
                                allow_partial=self.partial)
                if path:
                    self.report.emit(str(path))
                return
            modes = ["Baseline", "Hybrid"] if self.mode == "Compare" else [self.mode]
            if self.job != "collect" and self.mode != "Geometry" and self.model is None:
                self.status.emit("Loading recognition model…")
                if self.model_folder:
                    from manager_jobs import load_model
                    self.model = load_model(self.model_folder)
                else:
                    self.model = load()
            if not self.path and not self.isInterruptionRequested():
                self.status.emit("Opening camera…")
                cap = open_camera(self.camera)
                if cap is None:
                    raise RuntimeError("Camera unavailable. Check the device index and Windows camera access.")
                w, h = map(int, self.resolution.split(" × "))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                if self.job == "live":
                    self.feed = CameraFeed(cap)
                    self.feed.start()
                    cap = None  # release belongs to the capture thread
            start = None
            previous = None
            while not self.isInterruptionRequested():
                if self.feed:
                    item = self.feed.next_frame(previous)
                    if item is previous:
                        continue
                    previous = item
                    frame = item[1]
                else:
                    frame = cv2.imread(self.path) if self.path else cap.read()[1]
                if frame is None:
                    raise RuntimeError("Could not read the selected image or camera stream.")
                results = [] if self.job == "collect" else [
                    recognize(self.model, frame, mode, self.size, **self.settings) for mode in modes]
                now = perf_counter()
                if start is None:
                    start = now
                else:
                    self.frames += 1
                    self.fps = self.frames / max(.000001, now-start)
                self.latest = (frame, results, self.fps)
                if self.path:
                    return
                if not results:
                    self.msleep(12)
        except Exception as exc:
            self.error.emit(redact(exc))
        finally:
            if self.feed and self.feed.ident is not None:
                self.feed.stop_requested.set()
                self.feed.join()
            if cap is not None:
                cap.release()
