# Public synthetic benchmark

Source: [Teodor Kostadinov's repository](https://github.com/TeogopK/Playing-Cards-Object-Detection/tree/6da007263c51cf5a44a3c06ea840030ff72ce678/data/synthetic_dataset), described by the repository as CC0. The synthetic dataset originates from [Andy8744 on Kaggle](https://www.kaggle.com/datasets/andy8744/playing-cards-object-detection-dataset).

The importer draws 200 filenames without replacement using Python 3.12 and seed 42 from the sorted first GitHub contents response for test/images (limited to 1,000 entries). The saved index freezes the selection. This is a convenience sample, not a random sample of the entire source dataset. No predictions were used to choose images.

Run `python src/public_cards.py` from the project directory to fetch missing files and rebuild annotations.csv. Run `python src/evaluate.py --split public` or select **Evaluation → public → Run comparison**. Repeated labels for opposite corners are counted once. The original YOLO files are preserved under labels. Filename hashes in the CSV refer to the JPEG contents.

Use for offline integration checks. Overlap with pretrained model data is unknown. Synthetic scenes may include overlap or backgrounds beyond the intended scope of the webcam pipeline. The condition columns use "synthetic" as a source marker. No real lighting or camera settings were recorded. Keep pilot and test independent for real-world tuning and evaluation.
