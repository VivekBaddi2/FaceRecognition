# Celebrity Face Recognition System

A real-time facial recognition application built using Python, OpenCV, and the `face_recognition` library.

The application detects faces through a webcam, compares them against a database of known celebrity faces, and displays the recognised person's name or **Unknown** if no sufficiently close match is found.

## Features

- **Real-time Face Detection:** Detects faces through a webcam.
- **Celebrity Recognition:** Identifies celebrities using facial encodings.
- **Multi-Face Recognition:** Detects and recognises multiple faces simultaneously.
- **Unknown Face Detection:** Classifies faces that don't match the known dataset as Unknown.
- **Face Bounding Boxes:** Draws rectangles around detected faces.
- **Name Labels:** Displays the recognised person's name near their face.
- **Facial Embedding Storage:** Generates and stores facial encodings in a compressed `.npz` file.
- **Optimised Startup:** Loads previously generated facial encodings instead of processing the entire dataset every time.

## Tech Stack

- Python
- OpenCV
- face_recognition
- dlib
- NumPy

## How It Works

The application follows a simple facial recognition pipeline:

1. **Dataset Loading:** Reads celebrity face images from the dataset.
2. **Face Detection:** Detects faces in each reference image.
3. **Face Encoding:** Converts detected faces into 128-dimensional facial embeddings using dlib.
4. **Embedding Storage:** Saves the generated embeddings and corresponding names in an `.npz` file.
5. **Live Face Detection:** Captures frames from the webcam and detects faces.
6. **Face Matching:** Compares live facial embeddings against the stored embeddings using face distance.
7. **Identity Classification:** Displays the closest matching identity if it falls within the configured threshold; otherwise, displays Unknown.

## Dataset

This project uses the [Celebrity Face Image Dataset](https://www.kaggle.com/datasets/vishesh1412/celebrity-face-image-dataset) from Kaggle.

The dataset contains photographs of multiple Hollywood celebrities.

The dataset is not included in this repository. Download it separately and extract the zip file such that the folder structure looks like this:

```text
Celebrity Faces Dataset/
├── Angelina Jolie/
├── Brad Pitt/
├── Johnny Depp/
├── Robert Downey Jr/
├── Tom Cruise/
└── ...
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/VivekBaddi2/FaceRecognition.git

cd FaceRecognition
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

Activate it:

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install numpy opencv-python face-recognition
```

Note: `face-recognition` depends on dlib. Its installation requirements may vary depending on your operating system and Python environment.

**4. Download and organise the dataset**

Download the dataset from Kaggle and place the "Celebrity Faces Dataset" folder inside the project's main directory.

**5. Generate facial embeddings**

```bash
python prepare_dataset.py
```

This generates:

```text
face_data.npz
```

The file contains the facial encodings and their corresponding celebrity names.

**6. Run the application**

```bash
python main.py
```

Allow webcam access when prompted.

Press `q` to exit the application.

## Configuration

The recognition threshold can be adjusted in `main.py`:

```python
tolerance = 0.50
```

A lower tolerance makes matching stricter, while a higher tolerance makes matching more permissive.

The appropriate threshold depends on the dataset, image quality and recognition requirements.



## Disclaimer

This project is built for educational and experimental purposes.

It uses a pretrained facial recognition model and a custom celebrity face embedding database. It does not train a neural network from scratch.

Recognition results are not guaranteed to be accurate. False positives and false negatives are possible.

## Author

**Vivek Baddi**

Built with Python, curiosity, and a lot of experimentation.
