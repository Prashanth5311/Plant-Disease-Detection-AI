
# 🌱 Plant Disease Detection Using Deep Learning

## 1. Project Overview

Plant Disease Detection Using Deep Learning is an AI-based application designed to identify plant leaf diseases from uploaded leaf images.

The system uses Convolutional Neural Networks (CNN) and Transfer Learning techniques to classify plant diseases. It implements and compares two deep learning architectures:

- EfficientNet
- MobileNet

The trained models are integrated into a Flask-based web application that allows users to upload plant leaf images and receive disease predictions.

The application also provides disease information and recommended management practices to help users understand and respond to detected plant diseases.

## 2. Objectives

- Develop an automated plant disease detection system.
- Apply deep learning for image classification.
- Implement EfficientNet and MobileNet architectures.
- Compare the performance of both models.
- Develop a user-friendly web application using Flask.
- Provide disease information and suggested management practices.
- Evaluate model performance using standard classification metrics.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras |
| CNN Architecture | EfficientNet |
| CNN Architecture | MobileNet |
| Web Framework | Flask |
| Frontend | HTML, CSS |
| Image Processing | Pillow |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib |
| Evaluation | Scikit-learn |

## 4. System Architecture

The proposed system follows these steps:

1. User uploads a plant leaf image.
2. Flask receives the uploaded image.
3. Image preprocessing is performed.
4. The processed image is passed to the trained deep learning model.
5. The model predicts the plant disease class.
6. The application displays the prediction result.
7. Disease information and recommended management practices are displayed.

### Architecture Diagram

```text
        USER
          |
          v
   Upload Leaf Image
          |
          v
    Flask Web Application
          |
          v
    Image Preprocessing
          |
          v
   Deep Learning Model
          |
     +----+----+
     |         |
     v         v
 EfficientNet  MobileNet
     |         |
     +----+----+
          |
          v
   Disease Prediction
          |
          v
  Disease Information
          |
          v
 Management Suggestions
          |
          v
   Display Results
```

## 5. Deep Learning Models

### EfficientNet

EfficientNet is a convolutional neural network architecture that balances network depth, width, and resolution to achieve computational efficiency.

### MobileNet

MobileNet is a lightweight CNN architecture designed for efficient image classification with reduced computational requirements.

### Model Comparison

The project implements both architectures to study their performance differences.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Training and Validation Loss

Actual performance values should be taken from the generated evaluation reports.

## 6. Project Modules

### Module 1: Dataset Preparation
- Load plant leaf images.
- Organize images into disease categories.
- Split the dataset into training, validation, and testing sets.

### Module 2: Image Preprocessing
- Resize images.
- Normalize pixel values.
- Apply model-specific preprocessing.

### Module 3: Model Training
- Train EfficientNet.
- Train MobileNet.
- Save trained models.

### Module 4: Model Evaluation
- Calculate classification metrics.
- Generate confusion matrices.
- Generate accuracy and loss graphs.
- Compare model performance.

### Module 5: Web Application
- Develop Flask backend.
- Create image upload functionality.
- Load trained models.
- Display prediction results.

### Module 6: Disease Information
- Display disease descriptions.
- Provide suggested management practices.
- Present preventive measures.

## 7. Project Folder Structure

```text
Plant-Disease-Detection-AI/
│
├── app.py
├── train.py
├── split_dataset.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── efficientnet.keras
│   ├── mobilenet.keras
│   ├── class_names.json
│   └── model_config.json
│
├── reports/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── efficientnet_metrics.csv
│   └── mobilenet_metrics.csv
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
└── .gitignore
```

## 8. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Prashanth5311/Plant-Disease-Detection-AI.git
```

### Step 2: Navigate to Project Folder

```bash
cd Plant-Disease-Detection-AI
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open in Browser

```text
http://127.0.0.1:5000/
```

Upload a plant leaf image and view the predicted disease and recommended management practices.

**Note:** The trained model files must be present in the models directory before running the application. Dataset and training are not required to run inference if the trained models are already available.

## 9. Dataset

The project uses a labelled plant leaf image dataset for training and evaluation.

A commonly used dataset for this research area is PlantVillage.

Dataset:
https://www.kaggle.com/datasets/emmarex/plantdisease

The dataset contains images of healthy and diseased plant leaves across multiple categories.

## 10. Research Contribution

The main contributions of this project are:

1. Implementation of two transfer learning architectures for plant disease classification.
2. Comparative evaluation of EfficientNet and MobileNet.
3. Integration of trained deep learning models into a Flask-based application.
4. Development of a user-friendly plant disease prediction interface.
5. Presentation of disease-related information and suggested management practices.

## 11. Applications

- Agricultural disease identification.
- Smart farming systems.
- Precision agriculture.
- Crop health monitoring.
- Agricultural decision-support systems.

## 12. Future Enhancements

- Add more plant species and disease categories.
- Integrate explainable AI using Grad-CAM.
- Develop an Android application.
- Support real-time camera-based disease detection.
- Improve model performance using data augmentation.
- Deploy the application on a cloud platform.

## 13. Limitations

- Prediction accuracy depends on image quality.
- Similar-looking diseases may be difficult to distinguish.
- Performance may vary under different lighting and environmental conditions.
- Model predictions should be verified by agricultural experts before treatment decisions.

## 14. Conclusion

This project demonstrates the application of deep learning and transfer learning for automated plant disease detection.

EfficientNet and MobileNet are implemented and evaluated for plant leaf image classification. The trained models are integrated into a Flask web application to provide an accessible interface for disease prediction.

The system demonstrates the potential of AI-based image classification in agricultural decision support.

## 15. Author

**Project:** Plant Disease Detection Using Deep Learning

**Degree:** M.Tech – Computer Science and Engineering

**Technologies:** Python, TensorFlow, EfficientNet, MobileNet, Flask

**GitHub:** https://github.com/Prashanth5311/Plant-Disease-Detection-AI
