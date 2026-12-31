# Real-time playing card recognition using homography and YOLO

## Getting started on Windows

Run **Setup.cmd** with Python 3.12 and uv installed, then open **CardLab.cmd**. Geometry mode works without weights. For card recognition, follow the checkpoint instructions below. To download the optional public benchmark after setup, run this command in PowerShell from the repository root.

~~~powershell
& "$env:LOCALAPPDATA\CardLab\env312\Scripts\python.exe" -B src/public_cards.py
~~~

## Dataset Manager

Open **CardLab.cmd → Dataset Manager** for local folder imports, CPU training and evaluation. The **Dataset** tab still handles guided photo and webcam collection. The separate portable tester does not include training.

1. Select **Keep existing splits** or **New automatic split** before choosing **Import folder**. Select the parent folder containing the images, labels and class list. The importer walks subfolders, copies decoded images as PNGs with generated names, and leaves the originals untouched. Allow space for these copies and temporary training files.
2. Review the detected formats, split totals and class counts. Use **Previous**, **Next**, **Original** and **Annotations** to inspect the labels. Imported sets have timestamped IDs. Reimport with a new split to create another copy.
3. Choose **Fine-tune selected** with the verified original or a saved model, or **Train from scratch** for a new YOLO11n detector. Set the epoch count and image size, then click **Train**. Start with one epoch to check the pipeline. Each completed run saves a new model automatically. **Cancel job** stops the worker and discards unfinished training.
4. Select a model, image size and split, then click **Evaluate**. Choose **test** for held-out results. Check **Predictions** against **Annotations**. The latest evaluation for that dataset replaces its previous preview and report.
5. Click **Use for recognition** to apply a 52-card model to new photos and live sessions until restart. Choose **Original** and click again to switch back. Other class sets stay in Dataset Manager. The guided **Evaluation** and **Research & reports** tabs always use the original verified checkpoint.

### Supported inputs

| Format | Folder contents | Available actions |
| --- | --- | --- |
| YOLO detection | Matching image and text stems under images and labels, or side by side. Each line contains class ID, center x, center y, width and height in normalized coordinates. Supply names in a root data.yaml or classes.txt in ID order. | Train, predict and score boxes |
| CSV boxes | annotations.csv or _annotations.csv with filename, class, xmin, ymin, xmax and ymax in pixels, one row per object | Train, predict and score boxes |
| Image labels | CardLab annotations.csv with filename and ground_truth JSON arrays, a filename and class or label CSV, or folders named for card codes or listed classes | Predict and score image identities |
| Photos only | JPEG, PNG, WebP, BMP or TIFF | Preview and predict without accuracy scores |

Use standard card codes such as AS, 10H and KD. Card-only training uses all 52 output labels, even if a subset is present. Without a class list, numeric YOLO IDs use generic names such as class_0. Verify class names before training. An empty YOLO text file marks an image as a known negative. Missing labels are never assumed to mean an empty image. Segmentation polygons and COCO JSON are unsupported.

Existing train, val, valid, validation and test subfolders are recognized. Unassigned groups are split deterministically with seed 42. By default about 80% go to training and the remainder is divided between validation and test. Ratios are by group, so small sets can differ. Three independent groups are needed for three nonempty splits. Exact decoded duplicates are removed, and shared CSV arrangement IDs stay together. Check that near-duplicates and related sessions do not cross splits. Training needs at least one positive training box and annotated validation data. Test images are excluded from training. Do not use the same images to train and claim independent test performance.

Evaluation uses direct YOLO predictions at 0.50 confidence. Boxes match one-to-one by class with intersection over union of at least 0.50. Image labels compare unique identities. Precision, recall and F1 pool the matches across labeled images. Exact matches have no missed or extra detections. Unlabeled images receive predictions only. The model's training validation metrics are separate from this evaluation.

The Git-ignored library/ folder holds managed datasets, predictions and saved weights. Treat it as private because pictures can contain identifying details. The weights.pt files contain tensors for CardLab's loader and require the accompanying model.json. They are separate from the original models/best.pt. Keep the local library when moving your work to another computer.

## Windows tester release

The portable CardLab.exe opens the guided tester only. See [TESTER-GUIDE.md](TESTER-GUIDE.md). It saves photos under `%LOCALAPPDATA%\CardLabTester` and runs Baseline and Hybrid 640 at export. With permission, the first export downloads and verifies the checkpoint if no verified copy exists beside the EXE or in the previous CardLab profile. The release omits weights and local data. Run `CardLab.exe --self-test` after model setup and check diagnostic.txt in the tester folder. Open CardLab.cmd for the full research workspace and import the latest ZIP per tester in its report exchange. Lighting, background and camera angle are unreported unless measured separately. The condition column records the requested view and input source.

Run **Build.cmd** to rebuild the Windows tester and ZIP. It uses the environment installed by Setup.cmd under local app data, keeps temporary build files outside the project and filters build messages. Share only the tester ZIP after checking its contents. Running PyInstaller directly can show local paths.

## CardLab for Windows

Hybrid 640 now stops when remaining crop votes cannot change the set of accepted identities. A crop can add at most 0.30 because only the strongest crop per identity counts. If fewer than three labels qualify, every other label must stay below the threshold even with this boost. For three accepted labels, a challenger must also be unable to reach third place. Ties are evaluated. Scores, ordering and box locations can differ from exhaustive processing. Diagnostic crops and edges are completed on demand when you open a preview or save a snapshot.

Run `python src/benchmark_speed.py` for a paired benchmark. It rotates execution order across the same 200 public images, recording direct YOLO, exhaustive Hybrid and optimized Hybrid under `results/speed_*`. The timing covers CPU recognition without file reads, overlays, GUI refresh, optional diagnostic previews or camera capture. See `speed.csv` for aggregates, `timings.csv` for individual identities and timings, and `run.json` for any changed sets.

Desktop Hybrid 640 runs the same checkpoint on the original frame, a 90° rotation and up to three perspective-corrected crops. The two full-frame views are checked for red/black ink consistency. For each identity the stronger full-frame score gets weight 0.55, the weaker 0.30, and the best crop 0.30. Scores are capped at 1 and are not calibrated probabilities. The final threshold defaults to 0.5, with a candidate threshold of 0.2. The three highest qualifying identities are kept. This assumes one standard deck and at most three cards. Color correction assumes ordinary red/black printing.

Desktop Evaluation runs 640 by default. Add `--both` to the evaluation command to include 320. At 320 Hybrid uses only corrected crops. Select **Crops only** at 640 to inspect the previous detector. Geometry shows the proposed regions. Legacy preserves the original single-label-per-crop approach, also available in the standalone hybrid.py demo. The fusion comparison includes multiple views, color checks and a card count limit, so it cannot isolate the effect of rectification.

Use **Evaluation → public** for the synthetic development benchmark. These images have been inspected during development, so reserve independent photographs for final accuracy claims. Scores measure unordered card identities. Two copies of the same card count once.

Open **CardLab.cmd** in this directory after installation. The camera stays off until you click **Start camera**. To rebuild the environment, use **Setup.cmd** with uv available on PATH. The model is a separate local file as described below. The Qt application runs from source.

* **Recognition** accepts a webcam or an image. Baseline runs once on the whole image. Hybrid processes each rectified crop. Compare runs both sequentially on the same frame (left baseline, right hybrid). Geometry shows only the OpenCV candidates. Switch the view selector to inspect edges and crops. Save snapshot writes the raw frame, available processing views, predictions and settings under `results/snapshots`.
* **Settings** persists camera index, requested resolution, confidence, Canny thresholds, contour area limits, polygon tolerance, closing, crop size and border. Stop capture before changing settings. Open the photo again to apply changes. Both desktop recognizers default to 640 pixels. Separate command-line scripts retain their original defaults.
* **Dataset** guides the next unfinished shot. Choose **Add photo** for an existing picture on your PC, or **Start camera** then **Capture & review** for a new shot. Stop the camera to switch back to photo import. Imported photos are saved as separate PNGs with generated filenames. The original stays unchanged. Confirm the actual labels, lighting, angle and background before saving. Leave the identities blank for an empty frame. Cancel to discard a proposed shot. Corrections to identities affect the entire arrangement. Use the original collector below for countdowns and retakes of saved shots.
* **Evaluation** requires a complete reviewed split. Run the pilot first. Use the same settings for all test comparisons. Each run writes summary, breakdown and per-frame CSVs, settings JSON and comparison PNG under `results`. Open previous runs using the report list. For default settings from a terminal, run `python src/evaluate.py --split pilot` or `python src/evaluate.py --split test` in the environment.

The evaluation uses micro-averaged identity counts. Each distinct prediction counts once at its highest confidence. An unknown contributes no identity and is recorded separately. A missing true card is a false negative. An empty prediction on an empty scene is an exact match. Undefined precision, recall and F1 are reported as zero. Check extra predictions and exact matches for empty scenes.

Processing latency excludes disk reads, warm-up and overlay rendering. Inference includes the model prediction call and is part of processing time. Live sessions write sustained worker throughput to `results/live.jsonl` on stop, excluding the first frame and including capture and annotation. Display refresh is capped near 30 Hz. Measure each pipeline separately for live results. Compare mode measures the combined workload.

A Computer Vision group project at NUST, SMME, Robotics and AI. The central question is whether straightening each card before recognition improves accuracy enough to justify the extra CPU time.

The system reads one to three separated, face-up cards from one standard deck on a table. It also handles empty frames. Each identity combines rank and suit, such as `AS`, `10D`, `JC` or `2H`. The team is collecting independent evaluation images with human-confirmed labels. The project uses pretrained weights without retraining.

## Team

| Role | Responsibilities |
| --- | --- |
| Vision | Classical computer vision, homography, YOLO integration in both pipelines and CPU performance testing |
| Evaluation | Checkpoint permissions and class verification, dataset collection, recognition evaluation and live demo |

## Start here

Use **Python 3.12** and a terminal in the project root. For the live tools, connect a webcam, allow camera access and use a desktop session that can display OpenCV windows. You can inspect the collection plans and run the classical pipeline before obtaining the model.

### Create and activate an isolated environment

**macOS** (Terminal, zsh or bash)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows** (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`. You can also replace `python` in the commands below with `.\.venv\Scripts\python.exe`.

**Linux** (bash)

Install Python 3.12 with your distribution's matching virtual environment support, such as `python3.12-venv` on Ubuntu. If OpenCV reports a missing `libGL.so.1`, install the distribution's OpenGL runtime, such as `libgl1` on Ubuntu.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

### Install and check dependencies on any platform

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python src/collect_dataset.py --status
```

[requirements.txt](requirements.txt) uses version ranges. Keep the desktop `opencv-python` package in this environment. Headless variants lack the required GUI. Both recognizers request CPU inference. To choose a CPU-specific PyTorch build, use the [PyTorch installer](https://pytorch.org/get-started/locally/) for your operating system before installing the requirements.

Run `python src/camera_test.py` to check the camera and actual resolution. Press lowercase **q** in the preview to release the device. Run one camera program at a time. Use `deactivate` when finished.

## Pretrained checkpoint

The baseline, hybrid pipeline and model inspection tool expect **`models/best.pt`**. The [upstream detector](https://github.com/alexthecreatorg/playing-card-detector) describes a YOLO11n checkpoint fine-tuned on the [Augmented Startups Playing Cards dataset](https://universe.roboflow.com/augmented-startups/playing-cards-ow27d) for all 52 standard cards.

**Weights are excluded from Git.** The checkpoint metadata mentions AGPL-3.0, but the upstream repository provides no separate license clarifying redistribution of this fine-tuned file. Confirm the intended use with the author and review the [Ultralytics terms](https://www.ultralytics.com/license) and [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository). Keep the weights and upstream checkout out of commits while permission is unresolved.

1. Once authorized, open the [source revision used by the team](https://github.com/alexthecreatorg/playing-card-detector/tree/36bd872292a6ccfc90e049a34ee87c6d9015d01c). Select `best.pt` and download the raw file.
2. Save it as `models/best.pt` in your project checkout. Verify the file **before loading it**. The reference file is 5,526,170 bytes (5.27 MiB).
3. Run the following command from the project root.

```sh
python -c "from pathlib import Path; import hashlib; p=Path('models/best.pt'); print(p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())"
```

Compare the digest with this SHA-256 value.

```text
3ac37516fc0fcc2b8aaa855ad5626dd783ff9d154b273d92699188b38059f84e
```

If the size or digest differs, check the source revision before proceeding. With a verified file, run `python src/model_test.py` and check that it lists 52 identities. A stock COCO detector has different classes. Jokers are unsupported.

## Run the project

| Command | What to expect | Controls |
| --- | --- | --- |
| `python src/baseline.py` | YOLO on each full camera frame, with boxes, confidence and timing | **q** exits |
| `python src/classical_cv.py` | Six-panel view of preprocessing, contours and rectified cards | Adjust Canny sliders, **s** saves, **q** exits |
| `python src/hybrid.py` | Six-panel view with identity overlays, crops and timing | Adjust Canny sliders, **S** saves, **Q** exits |
| `python src/collect_dataset.py` | Choose pilot or test and collect labelled PNGs | See the controls below |

Camera index 0 is the default. The collector accepts `--camera 1` for a second camera. The live recognition scripts use their own `CAMERA_INDEX` constants. The camera helper requests 1280 × 720 and uses the resolution the device supplies. The baseline uses its own OpenCV capture loop. The classical binary threshold slider applies only in threshold segmentation mode.

## Architecture

| Stage | Current implementation |
| --- | --- |
| Baseline | Full BGR frame → YOLO at input size 640 → detections. The two printed corners can produce multiple detections for one card. |
| Classical CV | Grayscale → 5 × 5 Gaussian blur → Canny (initially 50 / 150) → contour filtering → convex quadrilaterals → ordered corners → perspective warp of the original color frame to 250 × 350 pixels. |
| Hybrid | Add a 20-pixel border to each rectified crop and run YOLO once per crop at size 320. Select the highest-confidence detection passing the 0.5 threshold. Match it to the original four corners and mark unmatched candidates `Unknown`. |
| Collector | Read the camera independently, confirm labels with the operator and save the original pixels. Blur and similarity warnings never assign identities. |

Both recognizers use the same checkpoint and a 0.5 confidence threshold. The hybrid dashboard shows up to three crops and saves all extracted crops. Its frame processing time runs from preprocessing through prediction selection. Live FPS includes acquisition, rendering and event handling. CV and YOLO times are components of the frame time. Adding them to the total would double-count work.

Classical and hybrid saves go into timestamped directories under `results/classical_cv/` and `results/hybrid/`. Hybrid saves include the input, intermediate images, overlays, individual crops, YOLO plots, dashboard and `metadata.json`. The optional `test_static_image()` helper in `src/hybrid.py` expects a local saved capture. A fresh checkout has no historical results.

## Directory structure

```text
PlayingCardRecognition/
├── src/
│   ├── baseline.py
│   ├── classical_cv.py
│   ├── hybrid.py
│   ├── collect_dataset.py
│   ├── camera_test.py
│   └── model_test.py
├── data/
│   ├── pilot/
│   │   ├── images/
│   │   ├── collection_plan.json
│   │   ├── annotations.csv
│   │   └── progress.json
│   └── test/                  # Same layout as pilot
├── models/                    # Local best.pt goes here
├── results/                   # Generated locally on save
├── requirements.txt
├── README.md
└── TODO.md
```

All commands use paths relative to the checkout. Script data paths resolve from the project root using `pathlib`.

## Collect the evaluation dataset

Use separate sessions for tuning and testing. The pilot has five arrangements, one per scene type. The test plan has 40 arrangements. Both use five shots per arrangement.

| Test scene | Arrangements | Images |
| --- | ---: | ---: |
| Single card | 10 | 50 |
| Two cards | 10 | 50 |
| Three cards | 14 | 70 |
| Challenging conditions | 4 | 20 |
| Empty surface | 2 | 10 |
| **Total** | **40** | **200** |

The fixed test seed is `20261228`. All 52 identities appear in the suggested test plan. Corrections can change actual coverage, so check the summary. Keep cards separated and face-up. The challenging scenes cover low light, glare or uneven illumination, clutter and mild partial occlusion.

```sh
python src/collect_dataset.py --split pilot
python src/collect_dataset.py --split pilot --interval 5 --camera 0
python src/collect_dataset.py --status --split pilot
python src/collect_dataset.py --split test
python src/collect_dataset.py --status
```

Choose one collection command at a time. Start test collection after tuning is complete. The default interval is three seconds. Status checks are read-only and require no camera.

1. Place the suggested cards, then confirm them in the terminal or type the actual identities separated by spaces. The count must match the scene. Empty scenes use `[]`.
2. Focus the preview. Start the countdown and vary orientation, position, distance and viewing angle between shots. Inspect the thumbnails for blur or near duplicates. Warnings are advisory.
3. After five shots, request the next arrangement. Check the actual condition, lighting, background and camera angle for every image. Edit discrepancies before confirming.
4. Place the next cards and confirm again. Restarting the same split resumes the first incomplete arrangement. Check `--status` for pending reviews and missing files before handoff.

| Key | Action |
| --- | --- |
| **Enter** | Confirm placement of the displayed identities |
| **Space** | Start or pause the automatic countdown |
| **C** | Capture the current frame manually and pause |
| **R** | Arm or cancel a retake of the latest shot in this arrangement. Use **C** or **Space** for the replacement |
| **E** | Edit in the terminal. An identity correction applies to the whole arrangement, a condition edit to one shot |
| **N** | Request review and advance after five shots |
| **Y** / **B** | Confirm displayed conditions or return from review |
| **Q** | Request exit. In review, **Y** confirms and exits when quitting, or **Q** defers unfinished review |

The CSV stores one row per frame. Decode `ground_truth` as a JSON array, for example `["AS", "10D"]`. Condition fields stay blank until confirmed. The collector rebuilds progress from annotations and checks image references. Resolve any missing or orphaned PNGs before resuming. Every launch uses a new session ID.

### Private repository workflow

Use a short-lived branch for each task and review changes before merging. Keep one active collector per split. The repository includes collection plans and empty image directories. Annotations and progress stay local. Raw frames, local weights, the third-party checkout, generated dashboards and environment files are ignored.

For a handoff, share the matching image directory separately through approved private storage. Keep filenames unchanged and identify the matching metadata revision. Restore the images before using a populated split from another checkout. Run `python src/collect_dataset.py --status` and resolve discrepancies before collecting or evaluating. Review frames for personal information before sharing.

## Status and experimental roadmap

The desktop workspace and offline evaluator are implemented. The initial dataset manifests are empty. Comparative results and final deliverables still require real captures and measurements. See [TODO.md](TODO.md) for the checklist.

The proposed four runs cross two pipelines with two YOLO input sizes. Comparing each pair at a common size separates the effect of rectification from the current difference in input resolution.

| YOLO input size | Full-frame pipeline | Hybrid pipeline |
| --- | --- | --- |
| 320 | Planned baseline run | Current live default |
| 640 | Current live default | Planned hybrid run |

Use the 25 pilot frames to choose homography output resolution and tune parameters. Freeze the settings before collecting the 200 test frames. Run all four configurations on identical test inputs with the same CPU, weights and confidence threshold. Count each identity once per frame. Report precision, recall, F1, exact-set accuracy, median processing latency and sustained live FPS. Inspect failures by condition and card count.

### Known limitations

- No tracker or temporal smoothing is active. Labels may flicker. Sequential inference cost grows with candidate count.
- Weak edges, glare, clutter and touching cards can prevent a usable quadrilateral. Hybrid 640 retains the full-frame views when no regions are found.
- The identity-set protocol assumes one deck. It cannot distinguish duplicate physical copies of the same identity or measure box localization.
- The current live defaults use different input sizes. The dashboards alone cannot establish which pipeline performs better.
