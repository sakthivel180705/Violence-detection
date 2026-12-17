# Violence Detection in Videos

## Project Overview
This project detects potential violence in videos using a deep learning model. It uses a ResNet50-based image classification model to analyze sampled video frames and predict whether they contain violent or non-violent content.

## Technologies Used
- Python
- TensorFlow and Keras
- ResNet50
- OpenCV
- Streamlit
- Google Colab
- Roboflow

## Features
- Upload a video for analysis.
- Extract and analyze video frames.
- Predict potential violence using a trained deep learning model.
- Display the prediction result through a Streamlit web interface.

## Project Structure
```text
violence-detection/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    └── violence_detection_model.keras
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/violence-detection.git
cd violence-detection
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment
```bash
python -m venv .venv
```

### 3. Activate the environment on Windows
```powershell
.venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the application
```bash
streamlit run app.py
```

## Model
The model was trained using transfer learning with ResNet50 in Google Colab. The dataset was prepared using Roboflow.

## Disclaimer
This project provides preliminary predictions based on sampled video frames. It may produce incorrect results and should not be used as the sole basis for safety, security, or legal decisions.

## Author
Sakthivel.R
AIML Student
