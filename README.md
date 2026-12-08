# Edge-Based AI Monitoring System for Early Detection of Avian Diseases in Poultry Farms

An edge-oriented AI-based poultry health monitoring prototype that combines image classification, prediction uncertainty, environmental risk assessment and temporal evidence accumulation to support early identification of potential poultry health concerns.

## Overview

The system uses a deep learning-based image classifier to identify five poultry health conditions:

- Healthy
- Bumblefoot
- Coryza
- Chronic Respiratory Disease (CRD)
- Fowlpox

Instead of relying solely on a single image prediction, the system incorporates prediction confidence, uncertainty estimation, environmental risk factors and accumulated temporal evidence to determine whether an alert should be generated.

The prototype processes uploaded images locally and provides monitoring results through a web-based dashboard.

## Key Features

- **Multi-class Disease Classification:** Uses MobileNetV2 to classify poultry images into five health categories.
- **Uncertainty Estimation:** Uses prediction probabilities and entropy-based uncertainty estimation.
- **Environmental Risk Assessment:** Considers temperature, humidity and ammonia levels.
- **Temporal Evidence Accumulation:** Combines repeated observations using a time-decay mechanism.
- **Adaptive Alert Thresholding:** Adjusts alert thresholds according to environmental risk.
- **Monitoring Dashboard:** Displays classification results, confidence, uncertainty, evidence scores and alert status.
- **Historical Records:** Stores monitoring metadata using SQLite.
- **Model Evaluation:** Includes experiments comparing MobileNetV2, MobileNetV3Small and EfficientNetB0.

## Alert Generation Mechanism

The system uses temporal evidence accumulation and adaptive thresholding to determine whether a poultry health alert should be generated.

A single image prediction does not automatically trigger an alert. Instead, the system considers prediction confidence, uncertainty, environmental risk and evidence accumulated across repeated observations.

### Alert Workflow

1. **Single Observation:** The uploaded image is analysed by MobileNetV2. The system generates a predicted health class, confidence score and uncertainty estimate.

2. **Evidence Accumulation:** Disease-related evidence is accumulated across repeated observations using a time-decay mechanism.

3. **Environmental Risk:** Temperature, humidity and ammonia inputs contribute to the environmental risk score.

4. **Adaptive Threshold:** The alert threshold is adjusted according to the estimated environmental risk.

5. **Alert Decision:** The accumulated temporal evidence is compared against the applicable threshold to determine whether an alert should be generated.

### Demonstration

- **Analyze Image:** Performs a single image prediction and displays the classification and current alert status.
- **Run 3 Observations:** Performs three repeated observations using the uploaded image and demonstrates how temporal evidence accumulates across observations.

A single observation may display NORMAL because the accumulated evidence has not reached the alert threshold. Repeated observations may increase the evidence score and trigger an ALERT when the applicable threshold is crossed.

The alert mechanism is an experimental decision-support approach and has not been clinically validated for real poultry farm deployment.


## Application Screenshots

### 1. Dashboard
Provides an overview of the monitoring system, displaying key statistics and recent poultry health observations.

![Dashboard](screenshots/Dashboard.png)

### 2. Live Monitoring: Normal Status
Displays the AI classification result for an uploaded poultry image, including the predicted class, confidence, uncertainty, and temporal evidence. The alert status remains NORMAL when accumulated evidence is below the threshold.

![Live Monitoring Normal](screenshots/live_monitoring_normal.png)

### 3. Live Monitoring: Alert Status
Shows the monitoring result after repeated observations cause temporal evidence to exceed the configured threshold, triggering an ALERT.

![Live Monitoring Alert](screenshots/live_monitoring_ALERT.png)

### 4. Temporal Evidence Monitoring
Illustrates how evidence accumulates across repeated observations and how the system transitions from NORMAL to ALERT when the threshold is reached.

![Temporal Monitoring](screenshots/Temporal_monitoring.png)

### 5. Alert Notifications
Displays generated health-risk notifications, including the predicted disease class and accumulated temporal evidence.

![Alerts](screenshots/Alerts.png)

### 6. Historical Observations
Displays previously recorded monitoring results, including prediction class, confidence, evidence score, environmental risk, and alert status.

![History](screenshots/History.png)

## System Architecture

The system follows the workflow below:

1. Poultry image is uploaded through the React interface.
2. The backend applies the image-processing and frame-sampling policy.
3. MobileNetV2 generates class probabilities.
4. Prediction confidence and uncertainty are calculated.
5. Environmental risk is estimated using temperature, humidity and ammonia inputs.
6. Temporal evidence is accumulated across repeated observations.
7. An adaptive threshold is applied to determine the alert status.
8. Monitoring metadata is stored in SQLite.
9. Results are displayed on the dashboard.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI |
| Deep Learning | TensorFlow, Keras, MobileNetV2 |
| Database | SQLite |
| Model Evaluation | Python, Scikit-learn |
| Development Tools | VS Code, Git, GitHub |

## Model Performance

Three CNN architectures were evaluated using the same test dataset.

| Model | Accuracy | Macro ROC-AUC | Model Size | Inference Latency |
|---|---:|---:|---:|---:|
| MobileNetV2 | 90.56% | 0.9876 | 23.31 MB | 186.21 ms |
| MobileNetV3Small | 83.99% | 0.9737 | 8.63 MB | 153.70 ms |
| EfficientNetB0 | 91.38% | 0.9870 | 27.67 MB | 288.30 ms |

MobileNetV2 was selected for integration based on its balance of classification performance, model size and inference efficiency.

*Note: Inference latency represents the measured local experimental environment and may vary across hardware and software configurations.*

## Innovation Experiment

The prototype evaluates an alert-generation mechanism that combines:

- Prediction uncertainty
- Environmental risk
- Temporal evidence accumulation
- Adaptive alert thresholds

A controlled experiment compares a fixed-confidence baseline, a temporal-evidence approach and the complete uncertainty-aware adaptive mechanism.

The experiment uses grouped test images to simulate repeated observations. It is a proof-of-concept evaluation and does not represent real-world poultry farm deployment or clinical validation.

## Project Structure

```text
poultry_health_system/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── classification/
│   │   ├── database/
│   │   ├── detection/
│   │   └── risk/
│   ├── requirements.txt
│   └── test_*.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
│
├── experiments/
│   ├── evaluate_auc.py
│   ├── generate_evaluation_graphs.py
│   ├── innovation_experiment.py
│   ├── innovation_results.csv
│   └── train_comparison_models.py
│
├── ml/
│   ├── evaluation/
│   └── training/
│
├── models/
│   ├── comparison/
│   ├── poultry_mobilenetv2.keras
│   └── poultry_mobilenetv2_metadata.json
│
├── prepare_clean_dataset.py
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/ISharmaCodes/poultry-health-monitoring-system.git
cd poultry-health-monitoring-system
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment.

Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

The backend runs at:

`http://127.0.0.1:8000`

### 3. Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend runs at:

`http://localhost:5173`


## Sample Images for Testing

A small collection of sample poultry images is included in the `sample_images/` directory to help users test the application.

The folder contains one sample image for each supported health category:

- Healthy
- Bumblefoot
- Coryza
- CRD
- Fowlpox

### How to Test

1. Start the backend and frontend services.
2. Open the application in your browser.
3. Navigate to **Live Monitoring**.
4. Select an image from the `sample_images/` folder.
5. Click **Analyze Image** to view the classification result.
6. Click **Run 3 Observations** to demonstrate repeated monitoring and temporal evidence accumulation.

These images are provided for demonstration purposes only.

## Dataset

The project uses the Poultry Disease Detection dataset from Roboflow Universe.

Dataset: [Poultry Disease Detection – Roboflow](https://universe.roboflow.com/poultrydiseasedetection/poultry-disease-detection-quprj/dataset/9)

The cleaned dataset contains 4,871 images divided into training, validation and testing sets.

The dataset itself is not included in this repository.

## Project Scope and Limitations

- The current implementation is a local software prototype.
- Image input is provided through manual uploads rather than a live camera feed.
- Environmental readings are simulated inputs rather than measurements from physical sensors.
- The system does not use physical edge hardware such as Raspberry Pi or NVIDIA Jetson.
- Temporal monitoring is demonstrated through repeated image-based observations.
- The classifier identifies the five trained health categories and does not diagnose Avian Influenza.
- The system is intended as an experimental monitoring and decision-support prototype, not a replacement for veterinary diagnosis.

## Code Availability

The complete source code, model integration, evaluation scripts and experimental results are available in this repository:

[GitHub Repository](https://github.com/ISharmaCodes/poultry-health-monitoring-system)

## Authors

**Isha Sharma**  
**C. S. Gaayathri**

School of Computer Science and Engineering  
Vellore Institute of Technology, Vellore, India

## Project Guide

**Dr. Aswani Kumar Cherukuri**

School of Computer Science and Engineering  
Vellore Institute of Technology, Vellore, India

## Acknowledgment

We sincerely thank our project guide, Dr. Aswani Kumar Cherukuri, for his guidance and support throughout this project.