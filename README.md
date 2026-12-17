# 🏦 Portuguese Bank Marketing Prediction
### Machine Learning | Python | Scikit-learn | Streamlit

<p align="center">
  <strong>An End-to-End Machine Learning Project for Predicting Bank Term Deposit Subscriptions</strong>
</p>

## 🔗 Project Links

- **GitHub Repository:** [View Source Code](https://github.com/chshankar-dm/Portuguese-Bank-Marketing-ML)
- **Live Demo:** [Launch Streamlit Application](https://portuguese-bank-marketing-ml-drmyappdrlwykkmmdjbacuz.streamlit.app)

## 📌 1. Project Overview

The Portuguese Bank Marketing Prediction project is an end-to-end Machine Learning application developed to predict whether a bank customer is likely to subscribe to a term deposit based on customer demographics, financial information, previous campaign interactions, and economic indicators.

The project uses historical bank marketing campaign data to identify customer subscription patterns and generate predictive insights.

An interactive Streamlit application was developed and deployed to allow users to enter customer information and obtain subscription probability predictions.

## 🎯 2. Project Objectives

- Perform Exploratory Data Analysis (EDA) to understand customer behaviour and marketing campaign patterns.
- Clean and preprocess the banking dataset.
- Perform feature engineering and transformation.
- Develop and compare multiple Machine Learning classification models.
- Evaluate model performance using appropriate evaluation metrics.
- Identify an appropriate prediction decision threshold.
- Build an interactive customer prediction application.
- Deploy the application using Streamlit Community Cloud.

## 📊 3. Dataset Description

**Dataset:** Portuguese Bank Marketing Dataset

**File:** `bank-additional-full.csv`

The dataset contains information collected from direct marketing campaigns conducted by a Portuguese banking institution.

### Main feature categories

**Customer Information**
- Age
- Job
- Marital Status
- Education

**Financial Information**
- Credit Default
- Housing Loan
- Personal Loan

**Campaign Information**
- Contact Type
- Contact Month
- Day of Week
- Campaign Contacts
- Previous Contacts
- Previous Campaign Outcome

**Economic Indicators**
- Employment Variation Rate
- Consumer Price Index
- Consumer Confidence Index
- Euribor 3-Month Rate
- Number of Employees

**Target Variable:** `y`

The target variable indicates whether a customer subscribed to a term deposit (`yes` or `no`).

## 🛠️ 4. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Jupyter Notebook | Development and experimentation |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Data visualization |
| Scikit-learn | Machine Learning |
| Joblib | Model serialization |
| Streamlit | Web application development |
| Git | Version control |
| GitHub | Source code hosting |
| Streamlit Community Cloud | Application deployment |

## ⚙️ 5. Complete Project Workflow

### Step 1: Data Collection
Loaded the Portuguese Bank Marketing dataset and examined the dataset structure, dimensions, columns, and data types.

### Step 2: Exploratory Data Analysis (EDA)
Performed exploratory analysis to understand:
- Customer age and demographic distributions.
- Job and education categories.
- Marketing campaign contact patterns.
- Previous campaign outcomes.
- Economic indicators.
- Target variable distribution and class imbalance.

Used statistical summaries and visualizations to identify important patterns and relationships.

### Step 3: Data Cleaning and Preprocessing
Prepared the dataset for Machine Learning by:
- Checking missing and unknown values.
- Identifying duplicate records.
- Examining categorical and numerical features.
- Handling categorical variables.
- Preparing the target variable for classification.
- Separating input features and target variables.

### Step 4: Feature Engineering
Developed a reusable feature engineering process using a custom Python module named `bank_features.py`.

The feature engineering component is integrated into the model pipeline to maintain consistent transformations during model training and customer predictions.

### Step 5: Model Development
Developed and evaluated classification models using Scikit-learn.

Compared model performance using appropriate validation and evaluation techniques to identify a suitable predictive pipeline.

### Step 6: Model Evaluation
Evaluated model performance using classification metrics and supporting reports.

Generated evaluation outputs including:
- Cross-validation model comparison.
- Test-set evaluation.
- Threshold analysis.
- Lift and gains by decile.
- Permutation feature importance.
- Class imbalance strategy benchmarking.

### Step 7: Decision Threshold Optimization
Analysed different prediction thresholds to select a decision threshold for classifying customers as likely or unlikely to subscribe.

The selected threshold is stored in the model metadata and used by the Streamlit application.

### Step 8: Model Saving
Saved the trained Machine Learning pipeline using Joblib.

The following files are used by the deployed application:
- `bank_term_deposit_model.joblib`
- `model_metadata.json`

### Step 9: Streamlit Application Development
Developed an interactive web application using Streamlit.

Application features:
- Customer demographic inputs.
- Financial information inputs.
- Marketing campaign details.
- Economic indicator inputs.
- Subscription probability prediction.
- Customer subscription classification.
- Contact priority indication.

### Step 10: Deployment
Uploaded the project source code and required model artifacts to GitHub.

Connected the GitHub repository to Streamlit Community Cloud and deployed the application.

The deployed application provides a public URL for accessing the prediction system.

## 📁 6. Project Structure

```text
Portuguese-Bank-Marketing-ML/
│
├── app.py
├── bank_features.py
├── requirements.txt
├── README.md
│
├── PRCP_1000_Portuguese_Bank_Marketing_Analysis_FINAL.ipynb
│
├── model/
│   ├── bank_term_deposit_model.joblib
│   └── model_metadata.json
│
└── reports/
    ├── cv_model_comparison.csv
    ├── test_set_evaluation.csv
    ├── threshold_analysis.csv
    ├── lift_gains_by_decile.csv
    ├── permutation_importance.csv
    └── imbalance_strategy_benchmark.csv
```

## 💻 7. Installation and Execution

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone (https://github.com/chshankar-dm/Portuguese-Bank-Marketing-ML)
```

### Step 2: Navigate to the Project Folder

```bash
cd Portuguese-Bank-Marketing-ML
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 5: Access the Application

Open your browser and visit:

```text
http://localhost:8501
```

## 🌐 8. Live Application

Try the deployed application here:

**[🚀 Portuguese Bank Marketing Prediction – Live Demo](https://portuguese-bank-marketing-ml-drmyappdrlwykkmmdjbacuz.streamlit.app)**

Enter customer information and click the Predict Subscription button to view the estimated subscription probability and prediction result.

## 📈 9. Business Use Cases

This application demonstrates how Machine Learning can support banking marketing activities through:

- Customer subscription likelihood estimation.
- Marketing campaign prioritization.
- Data-driven customer targeting.
- Customer behaviour analysis.
- Marketing campaign performance insights.

These predictions are decision-support estimates and should not be treated as guaranteed customer behaviour.

## 🎓 10. Key Learning Outcomes

Through this project, I gained practical experience in:

- End-to-end Machine Learning workflows.
- Exploratory Data Analysis.
- Data preprocessing and feature engineering.
- Classification model development and evaluation.
- Model pipeline creation and serialization.
- Building interactive applications using Streamlit.
- Git and GitHub version control.
- Deploying Machine Learning applications to the cloud.

## 👨‍💻 Author

**Chintala Shankar Rao**

Interested in Data Science, Artificial Intelligence, Machine Learning and Data Analyst.

## ⭐ Acknowledgement

This project was completed as part of the PRCP-1000 Portuguese Bank Marketing project work.
