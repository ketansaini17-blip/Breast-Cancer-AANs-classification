# Breast Cancer ANN Classification

This project is a machine learning web application that classifies breast tumour samples as **Malignant** or **Benign** using an Artificial Neural Network.

The project uses the Breast Cancer Wisconsin dataset from Scikit-learn and includes model training, evaluation, saved model prediction, and a Streamlit web app.

## Project Features

* Loads the Breast Cancer Wisconsin dataset
* Preprocesses data using StandardScaler
* Trains an Artificial Neural Network using TensorFlow/Keras
* Evaluates the model using accuracy, classification report, and confusion matrix
* Saves the trained model and scaler
* Loads the saved model for prediction
* Provides a Streamlit web app for user input and prediction

## Model Performance

Test Accuracy:

```text
91.23%
```

Confusion Matrix:

```text
[[37  5]
 [ 5 67]]
```

Dataset labels:

```text
0 = malignant
1 = benign
```

## Tech Stack

* Python
* TensorFlow / Keras
* Scikit-learn
* Streamlit
* NumPy
* Joblib
* Git and GitHub

## Project Structure

```text
Breast-Cancer-AANs-classification/
├── app.py
├── models/
│   ├── breast_cancer_ann.keras
│   └── scaler.joblib
├── src/
│   ├── train_model.py
│   └── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone git@github.com:ketansaini17-blip/Breast-Cancer-AANs-classification.git
cd Breast-Cancer-AANs-classification
```

### 2. Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python src/train_model.py
```

### 5. Test saved model prediction

```bash
python src/predict.py
```

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Output Example

```text
Prediction: Malignant
Confidence: 99.86%
```

## Note

This project is for educational and portfolio purposes only. It is not a medical diagnosis tool.
