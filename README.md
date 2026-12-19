# Aquarium Object Detection – Dataset Preparation and YOLOv8

Data preparation and object detection on the Aquarium dataset, which has labeled images of seven kinds of aquatic animals: fish, jellyfish, penguin, shark, puffin, stingray and starfish. The project inspects and cleans the annotations, preprocesses and balances the images, and trains a YOLOv8 detector.

## Dataset

[Aquarium Combined v2 (raw-1024)](https://public.roboflow.ai/object-detection/aquarium) from Roboflow, released under **CC BY 4.0**. It has 638 images taken in two US aquariums. The images are not included in this repository, so download the TensorFlow CSV export from Roboflow.

| Split | Images | Objects |
|---|---|---|
| Train | 447 | 3,324 |
| Validation | 127 | 909 |
| Test | 63 | 584 |

The classes are imbalanced: fish has 1,961 training objects and starfish only 78.

## Workflow

1. **Inspection:** annotation columns, class distribution, objects per image, duplicates across splits, missing values and class labels
2. **Cleaning:** invalid bounding boxes (zero or negative size) are removed
3. **Analysis:** box sizes and a Welch t-test on fish vs shark box areas (shark boxes are significantly larger, p < 0.0001)
4. **Image processing:** colour channels, BGR vs RGB, grayscale, resizing, sharpening, blurring and normalization
5. **Preprocessing:** all images resized to 640×640
6. **Augmentation:** Albumentations is used to balance the classes
7. **Modelling:** conversion to YOLO format, training of YOLOv8n and evaluation on the test split

## Results (test set)

| Metric | Value |
|---|---|
| mAP50 | 0.7701 |
| mAP50-95 | 0.4762 |

| Class | Precision | Recall |
|---|---|---|
| fish | 0.839 | 0.623 |
| jellyfish | 0.810 | 0.828 |
| penguin | 0.862 | 0.622 |
| shark | 0.904 | 0.684 |
| puffin | 0.647 | 0.471 |
| stingray | 0.819 | 0.867 |
| starfish | 0.845 | 0.818 |

Puffin is the weakest class. The model was also tried on a few images that are not part of the dataset.

## Files

- `fishdetection4.ipynb` – the complete pipeline, with outputs
- `requirements.txt` – Python packages

## Run

The notebook was run on Google Colab with a GPU. Upload the dataset zip as `Aquarium Combined.v2-raw-1024.tensorflow.zip` and run the cells in order.

## Acknowledgement

Images and annotations by Roboflow, CC BY 4.0.
