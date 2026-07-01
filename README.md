# 🛡️ BotShieldAI
### AI-Powered Fake Account & Botnet Detection using Graph Neural Networks

---

## 📌 Overview

**BotShieldAI** is an AI-powered cybersecurity platform that detects **fake social media accounts** and **botnets** using **Graph Neural Networks (GNNs)** and Machine Learning.

Unlike traditional rule-based detection systems, BotShieldAI analyzes both **user behavior** and **network relationships** to accurately identify malicious accounts, coordinated bot activity, and suspicious interaction patterns.

The project provides a simple web interface built with Flask where administrators can upload datasets, train detection models, analyze results, and predict whether an account is genuine or fake.

---

# ✨ Features

- 🤖 Fake Account Detection
- 🌐 Botnet Detection
- 📂 Dataset Upload
- 🧹 Automated Data Preprocessing
- 📊 Feature Selection
- 🧠 Machine Learning Model Training
- 📈 Performance Evaluation
- 👤 User Authentication
- 🔐 Admin Dashboard
- 📉 Prediction History
- 📊 Graph & Visualization Support

---

# 🏗️ System Architecture

```
                Social Media Dataset
                        │
                        ▼
             Data Preprocessing
                        │
                        ▼
               Feature Engineering
                        │
                        ▼
            Graph Construction (GNN)
                        │
                        ▼
              Model Training
                        │
                        ▼
      Fake Account / Bot Detection
                        │
                        ▼
      Dashboard • Reports • Alerts
```

---

# 🧠 Tech Stack

## Backend

- Python
- Flask

## Machine Learning

- Scikit-Learn
- TensorFlow / Keras
- Graph Neural Networks (GNN)

## Data Processing

- Pandas
- NumPy

## Visualization

- Matplotlib
- Seaborn
- NetworkX

## Database

- MySQL

## Frontend

- HTML
- CSS
- Bootstrap

---

# 📂 Project Structure

```
BotShieldAI/
│
├── app.py
├── db.py
├── model.pkl
├── requirements.txt
│
├── dataset/
│      Dataset.csv
│
├── templates/
│      admin/
│      user/
│
├── static/
│      css/
│      images/
│      js/
│
├── models/
│
├── assets/
│      logo.png
│      screenshots/
│
├── README.md
│
└── LICENSE
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/BotShieldAI.git
```

Move inside project

```bash
cd BotShieldAI
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run application

```bash
python app.py
```

Open browser

```
http://127.0.0.1:5000
```

---

# 🚀 Workflow

```
Upload Dataset
        ↓
Preprocessing
        ↓
Feature Selection
        ↓
Graph Construction
        ↓
Model Training
        ↓
Prediction
        ↓
Result Visualization
```

---

# 📊 Machine Learning Pipeline

- Dataset Loading
- Missing Value Handling
- Label Encoding
- Feature Engineering
- Train/Test Split
- Graph Construction
- Model Training
- Prediction
- Accuracy Evaluation
- Result Generation

---

# 📈 Model Evaluation

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score

Algorithms Compared

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- Graph Neural Network (Future Enhancement)

---

# 🔒 Security Features

- Login Authentication
- Session Management
- Prediction Logging
- User Activity Tracking
- Admin Access Control

---

# 💡 Future Enhancements

- Real-time Twitter/X Monitoring
- Instagram Bot Detection
- Explainable AI (XAI)
- Dynamic Graph Neural Networks
- Cross-platform Detection
- REST API
- Docker Deployment
- Cloud Deployment (AWS/Azure)
- Mobile Application
- Live Threat Dashboard

---

# 🎯 Applications

- Social Media Platforms
- Cybersecurity Companies
- Government Agencies
- Digital Forensics
- Research Institutions
- Online Community Monitoring

---

# 👨‍💻 Authors

**Khushi Agarwal**

---

# 📄 License

This project is licensed under the MIT License.

---

# ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.

---
