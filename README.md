# Fashion Item Generator

A university deep learning project that classifies clothing items and recommends outfits based on the user's preferred style and season.

**Author:** Vîlcioiu Ștefan-Antonio  
**Study programme:** Software Engineering 
**University:** University of Craiova  
**Course:** Deep Learning

[Experimental Jupyter Notebook](Fashion_Item_Generator.ipynb) · [Fashionpedia Dataset](https://github.com/cvdfoundation/fashionpedia)

## Overview

The application combines a MobileNetV3 Small image classifier with a lightweight rule-based outfit recommendation system. A Tkinter desktop interface allows users to select a style and season and generate outfits using classified clothing images.

- **Styles:** Casual, Elegant, Streetwear and Sport.
- **Seasons:** Spring, Summer, Autumn and Winter.
- **Clothing categories:** Shirt, Top, Sweater, Jacket, Coat, Pants, Shorts and Shoes.
- **Important:** The system recommends combinations of existing clothing images. It does not generate new images or predict style and season with a neural network.

## Methodology

1. Read Fashionpedia annotations and crop individual clothing items using their bounding boxes.
2. Resize and pad the crops to 224 × 224 pixels.
3. Build a subset of up to 800 clothing crops, with a target 80/20 training–validation split. Crops from the same original photograph are kept in the same split to prevent data leakage.
4. Apply transfer learning to MobileNetV3 Small pretrained on ImageNet. Freeze the feature extractor and train the classifier for eight categories.
5. Evaluate using validation accuracy and cross-entropy loss, and save the checkpoint with the highest validation accuracy.
6. Classify the processed images with the trained model to build a catalog of predicted categories and confidence scores.
7. Generate an outfit by applying category-level style and season rules to the predicted catalog.

## Repository structure

```text
FashionItemGenerator/
├── Fashion.py                      # Tkinter desktop interface
├── Fashion_Item_Generator.ipynb    # Reproducible experiment and analysis
├── config.py                       # Categories, paths and random seed
├── preprocess_dataset.py           # Crop extraction and data splitting
├── model_utils.py                  # Model architecture and image transforms
├── train_model.py                   # Training and validation
├── build_catalog.py                 # Model inference and catalog creation
├── outfit_generator.py              # Style and season recommendation rules
├── requirements.txt
├── requirements-notebook.txt
├── models/                         # Model, catalog and training outputs
├── results/                        # Archived experimental metrics
│   └── training_metrics.json
└── dataset/                        # Download separately; not tracked
    ├── train/
    └── annotations/
        └── instances_attributes_train2020.json
```

The `dataset/processed_fashion/` directory is generated automatically. The dataset is excluded from GitHub because of its size. The results directory should contain the archived metrics from the reported experiment.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/VilciouStefan/FashionItemGenerator.git
cd FashionItemGenerator
```

### 2. Configure Python

Python 3.12 (64-bit) is recommended. Open the cloned directory in PyCharm and create a virtual environment using the project interpreter settings.

For Windows PowerShell, an alternative is:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For GPU acceleration (including NVIDIA GeForce RTX 2050), install a compatible CUDA-enabled version of PyTorch and torchvision using the instructions on the [official PyTorch installation page](https://pytorch.org/get-started/locally/). Install CPU builds if GPU acceleration is unavailable.

Then install the project dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebook.txt
```

Check GPU availability:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Tkinter is normally included in the standard Windows Python distribution. Verify it with `python -m tkinter`.

### 3. Download Fashionpedia

Download the training images and training annotations from the [official Fashionpedia repository](https://github.com/cvdfoundation/fashionpedia), respecting its data usage terms.

Extract them locally into the following structure:

```text
dataset/
├── train/
│   └── ... (original JPG images)
└── annotations/
    └── instances_attributes_train2020.json
```

Do not upload the dataset to GitHub. Internet access is also required on the first training run to obtain the pretrained ImageNet weights.

## Reproduce the experiment

### Option A — Jupyter Notebook

Start Jupyter from the repository root:

```bash
python -m jupyter notebook
```

Open [Fashion_Item_Generator.ipynb](Fashion_Item_Generator.ipynb).

- **Archived results:** Leave `RUN_EXPERIMENT = False` and run the cells in order. This mode requires `results/training_metrics.json` but does not require the dataset.
- **New training run:** Download the dataset first, set `RUN_EXPERIMENT = True`, and run all cells from the beginning. Set `FORCE_CPU = True` if required.

The notebook includes the training pipeline, split verification, accuracy and loss plots, and a synthetic test of the recommendation rules. New runs save their metrics, configuration and environment details under `models/`.

### Option B — Python scripts in PyCharm

Run the following commands in order from the project root, using the recommended quick configuration:

```bash
python preprocess_dataset.py --per-class 60
python train_model.py --epochs 3 --batch-size 8
python Fashion.py
```

The preprocessing step targets up to 480 crops (60 per class). Training automatically saves the best checkpoint and builds the prediction catalog. For the standard configuration, omit the arguments (up to 800 crops, 5 epochs, batch size 16).

To force CPU training:

```bash
python train_model.py --epochs 3 --batch-size 8 --cpu
```

To rebuild the catalog using an existing checkpoint and processed images:

```bash
python build_catalog.py --batch-size 8
```

### Recommended experimental configuration

| Parameter | Value |
|---|---|
| Model | MobileNetV3 Small |
| Initialization | ImageNet pretrained weights |
| Input size | 224 × 224 |
| Number of classes | 8 |
| Maximum crops per class (quick run) | 60 |
| Target train/validation split | 80% / 20%, by original image ID |
| Epochs | 3 |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Loss function | CrossEntropyLoss |
| Random seed | 42 |

These are the recommended settings for a new run, not a fully verified record of the original training command. Exact historical command-line arguments and dependency versions were not retained, so identical numerical results are not guaranteed.

## Experimental results

The following measurements come from the archived three-epoch training history.

| Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
|---:|---:|---:|---:|---:|
| 1 | 47.14% | 56.25% | 1.5130 | 1.3116 |
| 2 | 76.30% | **58.33%** | 0.7215 | 1.2304 |
| 3 | 87.24% | 57.29% | 0.4594 | 1.3107 |

**Best validation accuracy: 58.33% (epoch 2).**

Training accuracy continued to increase while validation accuracy plateaued and validation loss increased after epoch 2, suggesting possible overfitting. The best-validation checkpoint is therefore preferred over the last epoch.

These measurements describe validation performance only, not an independent test set. No trained baseline model was evaluated. An eight-class uniform random guess has a theoretical expected accuracy of 12.5%, which is not an experimentally trained baseline.

See the [notebook](Fashion_Item_Generator.ipynb) for the corresponding plots. The archived results should be stored in `results/training_metrics.json`; new training runs write to `models/training_metrics.json` without replacing the archive.

## Using the application

After preprocessing, training and catalog creation, run:

```bash
python Fashion.py
```

Choose a style and season in the Tkinter interface and generate an outfit. The system uses the classifier's predictions, category-level compatibility rules and confidence-weighted sampling. If a compatible item cannot be found, the application reports the missing item instead of inventing a prediction.

A checkpoint alone is not sufficient for the desktop application: the matching catalog and local processed image files are also needed.

## Limitations and future work

- The small subset limits generalization to diverse clothing images.
- Bounding-box crops may include background or other garments.
- Style and season compatibility are hand-written category-level rules rather than learned attributes.
- Confidence scores are not guaranteed to be calibrated probabilities.
- Future extensions could use a larger subset, an independent test set, a confusion matrix, additional architectures and learned style compatibility.

## References

1. Jia, M., et al. (2020). *Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset*. ECCV. [Paper](https://arxiv.org/abs/2004.12276) · [Dataset](https://github.com/cvdfoundation/fashionpedia)
2. Howard, A., et al. (2019). *Searching for MobileNetV3*. ICCV. [Paper](https://arxiv.org/abs/1905.02244)
3. Han, X., et al. (2017). *Learning Fashion Compatibility with Bidirectional LSTMs*. ACM Multimedia. [Paper](https://arxiv.org/abs/1707.05691)
4. [PyTorch](https://pytorch.org/) · [Torchvision](https://pytorch.org/vision/) · [Project repository](https://github.com/VilciouStefan/FashionItemGenerator)
