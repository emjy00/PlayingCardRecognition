# Project checklist

Use the [README](README.md) for setup and controls. Record decisions and experimental settings with the corresponding code revision.

## Team responsibilities

| Role | Pending work |
| --- | --- |
| Vision | Maintain both YOLO integrations, verify model loading, tune the vision pipeline and measure CPU latency and FPS. |
| Evaluation | Document checkpoint permissions, verify all 52 labels, collect and audit both splits, evaluate recognition accuracy and prepare the demo. |

Both members will agree on the final settings, review the four runs together and prepare the report and presentation.

## Implemented

- [x] Add the CardLab desktop workspace, launcher and setup script.
- [x] Implement offline scoring, per-frame error logs, group breakdowns, reports and live timing logs. Runtime validation is pending.

- [x] Add camera diagnostics and cross-platform camera initialization.
- [x] Run pretrained YOLO11n on the original camera feed using the CPU.
- [x] Detect card candidates with OpenCV, order the corners and rectify the color crops.
- [x] Associate each selected YOLO result with its original quadrilateral.
- [x] Display classical and hybrid dashboards with timing and timestamped result saving.
- [x] Add a human-confirmed collector with countdowns, retakes, review, resume and status checks.
- [x] Create separate pilot and test plans, CSV headers and initial progress files.
- [x] Document the checkpoint source and checksum, dependencies and local-only artifacts.

## 1. Prepare for collaboration and pilot collection

- [ ] **Evaluation** — Confirm checkpoint reuse and sharing terms with the author and review the Ultralytics license. Record permission or identify an alternative with clear terms.
- [ ] Confirm the private repository membership and image handoff location. Review the first commit for secrets, weights, local paths and camera frames.
- [ ] **Vision** — Verify installation, camera access and keyboard controls on team laptops. Check that the baseline and hybrid pipelines load the same checkpoint and run on CPU.
- [ ] **Evaluation** — Compare the 52 labels printed by `python src/model_test.py` with the collector's deck and check predictions against human-confirmed pilot labels.
- [ ] Test pause, retake, correction, interrupted review and resume with a physical camera.
- [ ] Collect **25 pilot images** in five arrangements. Confirm every identity and condition.
- [ ] Check all pilot images and run `python src/collect_dataset.py --status --split pilot`. Resolve missing files, pending reviews and unsuitable captures.

## 2. Tune using the pilot split

- [ ] Compare homography output resolutions at a fixed card aspect ratio. Include the current 250 × 350 crop. Hold YOLO input size constant during this experiment.
- [ ] Record crop readability, missed contours, identity errors and CPU latency for each resolution.
- [ ] Tune Canny thresholds, contour limits, polygon approximation, optional morphological closing, crop border and confidence threshold using pilot evidence.
- [ ] Confirm the four-run design below. Freeze the crop resolution, preprocessing, confidence threshold, checkpoint digest and timing protocol before testing. Record Python and package versions, CPU and camera settings.

## 3. Collect and audit the held-out test split

- [ ] Use separate recording sessions from the pilot. Capture **200 original PNGs** in 40 arrangements.
- [ ] Verify 50 single-card, 50 two-card, 70 three-card, 20 challenging and 10 empty frames against the plan.
- [ ] Confirm all 52 actual identities appear. Check CSV labels against images, especially corrections, empty scenes and occlusions.
- [ ] Run `python src/collect_dataset.py --status --split test`. Resolve all missing files and pending conditions. Freeze the test data and share the matching images privately.

## 4. Implement automated evaluation and run the comparison

- [x] Build an offline evaluation script that reads each original frame and its confirmed identity set. Reject missing images and incomplete labels.
- [ ] Count each predicted identity once per frame. Define handling for empty sets, duplicate corner detections and unknown candidates. Check these cases with small examples.
- [ ] **Vision** — Record per-frame predictions, errors and timings. Separate model warm-up, disk access, recognition latency and sustained live FPS.
- [ ] Run the proposed matrix on the same CPU, checkpoint, confidence threshold and test frames.

| Done | Pipeline | YOLO input size |
| --- | --- | ---: |
| [ ] | Full frame | 320 |
| [ ] | Hybrid with homography | 320 |
| [ ] | Full frame | 640 |
| [ ] | Hybrid with homography | 640 |

- [ ] Compare pipelines at each matched size. Report precision, recall, F1, exact-set accuracy, median processing time and sustained FPS with overlays enabled.
- [ ] Break down results by scene and condition. Inspect false positives on empty surfaces, missed boundaries and rank or suit errors.

## 5. Communicate the results

- [ ] Produce a four-run comparison table, accuracy and latency graphs, and representative failure examples.
- [ ] Write the report with methods, dataset provenance, reproducible settings, results, limitations and references.
- [ ] Prepare the presentation and live demo. Rehearse with the target camera and record a backup demonstration.
- [ ] Review the final package for attribution, permissions, private data and reproducibility.
