# 🎭 Mood & Age Detector

A webcam app that detects emotion and estimates age for up to 4 faces in real time. Built with Streamlit, OpenCV and DeepFace.

## Features

- Detects up to 4 faces at once
- Recognizes 7 emotions: happy, sad, angry, neutral, surprised, fearful and disgusted
- Estimates each person's age
- Live confidence bars for every emotion
- Confetti when an emotion changes (can be turned off)
- Sidebar sliders to adjust the age estimate

## Requirements

- Python 3.9 to 3.12
- A webcam
- Internet connection (model weights are downloaded on the first run)

## Setup

```bash
git clone https://github.com/chetan-kashyap-stack/Facial_Emotion_Age_Detection.git
cd Facial_Emotion_Age_Detection
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then click **START** and allow camera access.

## How it works

OpenCV finds faces in every video frame. DeepFace analyzes the emotion and age in a background thread, so the video stays smooth. Results are averaged over a few readings to reduce flicker.

## Note

Age and emotion results are estimates and can be wrong, especially in poor lighting. Please don't use them for any serious decision.