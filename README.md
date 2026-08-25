# 🎵 Audio Fingerprinting & AI Analysis System

An advanced full-stack application for **Audio Recognition**, **Genre Classification**, and **Noise Reduction**. This project uses Deep Learning (Autoencoders) and Fast Similarity Search (FAISS) to identify and categorize audio files with high precision.

---

## 🚀 Key Features

*   **Audio Fingerprinting**: Generate unique digital and neural signatures for any audio file.
*   **Neural Recognition**: Uses a Trained Autoencoder to identify songs even from noisy recordings.
*   **Genre Classification**: Automatically detects music genres (Jazz, Pop, Rock, etc.) using AI.
*   **Auto-Learning Database**: Automatically indexes new, unrecognized songs into the neural database.
*   **11-Stage Noise Cleaning**: Built-in "Moderate" and "Clear" noise reduction filters.
*   **Visual Analysis**: Real-time waveform visualizers and spectrogram generation.

---

## 🛠 Prerequisites

Before starting, ensure you have the following installed on your laptop:
*   **Python 3.8 or higher** (Download from [python.org](https://www.python.org/downloads/))
*   **pip** (included with Python)
*   **Microsoft C++ Build Tools** (Required for some machine learning libraries)

---

## 📥 Installation Steps

Follow these steps carefully to set up the project on your machine:

### 1. Download/Clone the Project
Download the project as a ZIP file and extract it to a folder, or clone it using Git:
```bash
git clone https://github.com/yourusername/audio-fingerprinting.git
cd audio-fingerprinting
```

### 2. Create a Virtual Environment (Recommended)
This keeps your global Python installation clean:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install All Dependencies
Install the required libraries listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Initialize the Engine (First-Time Only)
If you don't see the `.pkl` or `.index` files in the `models/` directory, you need to train the initial engine. 
1.  Run the application (see step 5).
2.  Log in as **admin** (Username: `admin`, Password: `admin123`).
3.  Click on the **"Optimize"** (Train Engine) button on the dashboard.

---

## 🚩 Running the Application

To start the server, run the following command in your terminal:
```bash
python app.py
```
After the server starts, open your web browser and go to:
👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 📂 Project Structure

*   `app.py`: The main Flask server and API routes.
*   `audio_utils.py`: Heart of the audio processing (Filtering, STFT, Spectrograms).
*   `models/`: Stores the AI model weights (`.pth`, `.pkl`, `.index`).
*   `static/`: Contains the CSS design, Javascript logic, and uploaded files.
*   `templates/`: The HTML pages for the user interface.
*   `Data/`: Permanent storage for the songs in the neural database.

---

## ⚠️ Important Notes for Students

1.  **Windows Stabilization**: The project contains a "Stability Fix" at the top of `app.py` to prevent ML library conflicts. Do not remove those lines.
2.  **Audio Formats**: The system works best with `.wav` and `.mp3` files.
3.  **Model Loading**: The first time you run an analysis, it may take 5-10 seconds to load the heavy neural models into RAM. Subsequence runs will be much faster.

---
**Developed with ❤️ for Advanced Audio Research.**
