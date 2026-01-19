# tiny_yolo

## Project Overview
This project implements a simplified version of the YOLO (You Only Look Once) object detection algorithm. It is designed to detect objects in images using a lightweight neural network architecture. The project includes scripts for data generation, training, and inference.

## Features
- Generate labeled data for training.
- Train a YOLO-based model on custom datasets.
- Perform inference to detect objects in new images.

## Prerequisites
- Python 3.8 or higher
- macOS or Linux operating system

## Setup Instructions

### 1. Create a Python Environment
It is recommended to use a virtual environment to manage dependencies. Follow these steps:

```bash
# Navigate to the project directory
tcd /Users/shakil/tmp/tiny_yolo/tiny_yolo

# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Install the required dependencies
pip install -r requirements.txt
```

### 2. Generate Data
To generate training data, use the `generate_data.py` script. This script will create labeled data in the `data/images` and `data/labels` directories.

```bash
python generate_data.py
```

### 3. Train the Model
Once the data is generated, you can train the YOLO model using the `train.py` script. The training script will use the data in the `data/` directory.

```bash
python train.py
```

### 4. Run Inference
After training, you can use the `infer.py` script to detect objects in new images. Place the images in the `data/images` directory and run the script:

```bash
python infer.py
```

## Project Structure
- `eval.py`: Script for evaluating the trained model.
- `generate_data.py`: Script for generating training data.
- `infer.py`: Script for running inference on new images.
- `train.py`: Script for training the YOLO model.
- `data/`: Contains subdirectories for images and labels.
  - `images/`: Directory for storing images.
  - `labels/`: Directory for storing labels.
- `requirements.txt`: Lists the Python dependencies for the project.

## Notes
- Ensure that the `data/images` and `data/labels` directories exist before running the scripts.
- Modify the scripts as needed to suit your specific dataset and requirements.

## License
This project is open-source and available under the MIT License.
