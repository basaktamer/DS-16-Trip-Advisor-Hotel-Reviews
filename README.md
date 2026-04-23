---
title: Hotel Sentiment Analysis
emoji: 🏨
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# 🏨 Hotel Review Sentiment Analysis with Deep Learning

![Accuracy](https://img.shields.io/badge/Accuracy-98.22%25-green)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%2F%20Keras-orange)

## 📌 Project Overview
This project leverages **Natural Language Processing (NLP)** and **Artificial Neural Networks (ANN)** to automate the classification of hotel guest feedback. By focusing on extreme sentiment (1-star and 5-star reviews), the model achieves high precision in identifying customer satisfaction levels, allowing for automated brand reputation auditing and real-time service recovery.

## 🎯 Aim & Target
* **Aim:** To move beyond manual review sorting by implementing a Deep Learning pipeline that transforms unstructured customer text into actionable business intelligence.
* **Target:** Build a high-performance classification model that exceeds 95% accuracy, comparing traditional vectorization against modern Neural Network architectures.

## 📊 Technical Workflow

### 1. Data Preprocessing & Visualization
* **Text Cleaning:** Standardized raw review text via tokenization and specialized cleaning.
* **Vectorization:** Utilized `CountVectorizer` to convert text data into numerical features for the model.
* **Insightful EDA:** Generated a custom-masked **WordCloud** in the shape of a hotel silhouette to visualize key drivers of 5-star experiences.

### 2. Model Architecture
Built using **TensorFlow/Keras**, the model features:
* **Sequential ANN:** A multi-layered dense network optimized for text classification.
* **Regularization:** Integrated Dropout layers to prevent overfitting and ensure high generalizability.
* **Performance:** Achieved a final validation accuracy of **98.22%**.

## 🛠️ Installation & Local Usage

To run the application locally on your machine using a Conda environment:

```bash
# 1. Create and activate the environment
conda create -n trip python=3.10 -y
conda activate trip

# 2. Install dependencies
pip install tensorflow streamlit scikit-learn pandas Pillow numpy

# 3. Launch the Streamlit app
streamlit run app.py