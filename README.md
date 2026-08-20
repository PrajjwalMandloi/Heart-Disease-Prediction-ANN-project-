# ❤️ Heart Disease Prediction using Artificial Neural Network

A Machine Learning / Deep Learning project that predicts the likelihood of heart disease using an Artificial Neural Network (ANN).

The trained model is integrated with a Streamlit web application where users can enter patient information and get a heart disease risk prediction.

---

## 📸 Application Screenshot

![Heart Disease Prediction App](./screenshots/h1_app1.png)
![Heart Disease Prediction App](./screenshots/h1_app2.png) 


## 📌 Project Overview

Heart disease is one of the major health concerns worldwide. This project uses patient health-related features to build an Artificial Neural Network model that predicts whether a patient is likely to have heart disease.

The project covers the complete Machine Learning workflow:

- Data preprocessing
- Train-test splitting
- Feature scaling
- Artificial Neural Network (ANN)
- Batch Normalization
- Dropout
- Model training
- Model evaluation
- ROC-AUC analysis
- Streamlit deployment

---

## 🎯 Objective

The main objective of this project is to:

- Build an ANN classification model for heart disease prediction.
- Apply data preprocessing and feature scaling.
- Improve model performance using Batch Normalization and Dropout.
- Evaluate the model using Accuracy, Loss and ROC-AUC.
- Deploy the trained model using Streamlit.

---

## 🧠 Model Architecture

The final ANN model uses:

```text
Input Layer
     ↓
Dense Layer (64 neurons)
     ↓
Batch Normalization
     ↓
ReLU Activation
     ↓
Dropout
     ↓
Dense Layer (32 neurons)
     ↓
Batch Normalization
     ↓
ReLU Activation
     ↓
Dropout
     ↓
Dense Layer (16 neurons)
     ↓
ReLU Activation
     ↓
Output Layer
     ↓
Sigmoid


Output

The model uses a Sigmoid activation function in the output layer because this is a binary classification problem.

The output represents the probability of heart disease.

Probability < 0.50 → Low Risk
Probability ≥ 0.50 → High Risk


📊 Model Performance

Different ANN configurations were evaluated during experimentation.

| Model                               |   Accuracy |       Loss | ROC-AUC |
| ----------------------------------- | ---------: | ---------: | ------: |
| Simple ANN                          |     87.50% |     0.4865 |  92.12% |
| ANN + Dropout                       |     86.41% |     0.3715 |  91.71% |
| ANN + Batch Normalization           |     86.41% |     0.3751 |  92.55% |
| ANN + Batch Normalization + Dropout | **87.50%** | **0.3622** |  91.91% |

The final model combines Batch Normalization and Dropout to improve training stability and reduce the risk of overfitting.

🛠️ Technologies Used
Python
NumPy
Pandas
Scikit-learn
TensorFlow
Keras
Streamlit
Joblib
Matplotlib

| File                | Description                                    |
| ------------------- | ---------------------------------------------- |
| `heart_app.py`      | Streamlit web application                      |
| `heart_model.keras` | Trained ANN model                              |
| `scaler.pkl`        | Saved StandardScaler used during preprocessing |
| `screenshots/`      | Screenshots of the Streamlit application       |
| `README.md`         | Project documentation                          |

🖥️ Streamlit Application

The project includes an interactive Streamlit interface where users can enter:

Age
Sex
Chest Pain Type
Resting Blood Pressure
Cholesterol
Fasting Blood Sugar
Resting ECG
Maximum Heart Rate
Exercise Angina
Old Peak
ST Slope

After entering the details, the application provides:

Heart disease risk prediction
Prediction probability
Patient summary

⚙️ Installation

git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction.git

cd Heart-Disease-Prediction

python3.11 -m venv venv

source venv/bin/activate

pip install -r requirements.txt

streamlit run heart_app.py



