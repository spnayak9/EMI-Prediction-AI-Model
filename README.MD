
# EMI Prediction Project

## Project Description

This project focuses on building a financial risk assessment platform using Machine Learning and Streamlit. The platform aims to assist users in understanding their EMI (Equated Monthly Installment) eligibility and calculating their maximum safe EMI amount based on their financial profiles.

The key objectives of this project are:

1.  **Data Exploration and Preprocessing:** Analyze the provided dataset, handle missing values, address data type inconsistencies, and perform necessary feature engineering.
2.  **Model Development:** Build and train machine learning models for two distinct tasks:
    *   **EMI Eligibility Prediction (Classification):** Develop a classification model to predict whether a user is eligible for EMI based on various financial and personal attributes.
    *   **Maximum EMI Amount Calculation (Regression):** Develop a regression model to estimate the maximum monthly EMI a user can safely afford.
3.  **Model Evaluation:** Evaluate the performance of the developed models using appropriate metrics for both classification and regression tasks.
4.  **Model Persistence:** Save the trained models for later use.
5.  **Streamlit Application Development:** Create an interactive web application using Streamlit to provide a user-friendly interface for accessing the EMI eligibility prediction and maximum EMI calculation functionalities.
6.  **MLflow Integration:** Integrate MLflow for experiment tracking, model logging, and model management.

The project utilizes Python libraries such as pandas for data manipulation, scikit-learn for model development, and Streamlit for the web application. MLflow is used to manage the machine learning lifecycle.

By providing these functionalities, the platform aims to empower users with insights into their financial capacity for taking on EMIs, thereby aiding in responsible financial planning.

## Problem Statement

Many individuals struggle to accurately assess their capacity to take on Equated Monthly Installments (EMIs), leading to potential financial strain or missed opportunities. The lack of a readily accessible and personalized tool for predicting EMI eligibility and calculating a safe maximum EMI amount hinders informed financial decision-making. This project aims to address this problem by developing a user-friendly platform that leverages machine learning models to provide accurate predictions and calculations, empowering users to manage their finances more effectively and confidently.

## Approach

This project will follow these key steps:

1.  **Data Exploration and Preprocessing**: Load the dataset and conduct thorough exploratory data analysis (EDA) to understand the data distribution, identify missing values, and analyze relationships between features. Preprocessing steps will include handling missing data, addressing data type inconsistencies, cleaning categorical variables, and potentially creating new features.
2.  **Model Development (Classification)**: Develop and train classification models (e.g., Random Forest, Logistic Regression, XGBoost) to predict a user's EMI eligibility status ('Eligible', 'High\_Risk', 'Not\_Eligible'). Techniques to handle potential class imbalance will be considered (e.g., SMOTE).
3.  **Model Development (Regression)**: Develop and train regression models (e.g., Linear Regression, Random Forest Regressor, XGBoost Regressor) to estimate the maximum safe monthly EMI amount. Model evaluation will focus on regression metrics like MSE, RMSE, and R².
4.  **Model Evaluation**: Evaluate the performance of both classification and regression models using appropriate metrics (e.g., accuracy, precision, recall, F1-score, confusion matrix for classification; MSE, RMSE, R², MAPE for regression).
5.  **Model Persistence**: Save the trained classification and regression models using a suitable method (e.g., `joblib` or MLflow artifacts) for deployment.
6.  **Streamlit Application Development**: Build an interactive web application using the Streamlit framework to allow users to input their financial details and receive predictions for EMI eligibility and maximum safe EMI amount.
7.  **MLflow Integration**: Utilize MLflow throughout the model development process to track experiments, log model parameters and metrics, and manage different model versions.

## Model Performance Summary

Here is a summary of the performance metrics for the models trained in this notebook, as logged by MLflow:

**Regression Models (Predicting \`max\_monthly\_emi\`)**

| Model Type                                        | Run Name                                        | MSE          | RMSE         | R²     | MAPE   |
| :------------------------------------------------ | :---------------------------------------------- | :----------- | :----------- | :----- | :----- |
| Linear Regression                                 | \`Linear Regression without Tuning\`              | 14823741.59  | 3850.16      | 0.75   | 1.6837 |
| Linear Regression with Hyperparameter Tuning      | \`Linear Regression with HyperParameter Tuning\`  | 14866543.78  | 3855.72      | 0.75   | 1.7267 |
| Linear Regression                                 | \`LinearRegression\_Model\`                        | 14823741.59  | 3850.16      | 0.751  | 1.684  |
| Linear Regression with Ridge                      | \`Linear\_Regression\_Ridge\_Regression\_Tuning\`     | 14823749.10  | 3850.16      | 0.751  | 1.684  |
| Lasso Regression                                  | \`Linear\_Regression\_L1\_L2\`                       | 17285507.30  | 4157.58      | 0.710  | 1.932  |
| Random Forest Regressor                           | \`RandomForest\_Regressor\_HyperParameterTuning\`   | 2028445.87   | 1424.24      | 0.966  | 0.227  |
| XGBoost Regressor                                 | \`XGBoost\_Regresssor\_Model\`                      | 1394416.73   | 1180.85      | 0.977  | 0.449  |
| Random Forest Regressor - All Features            | \`RandomForest\_AllFeatures\`                      | 2043526.63   | 1429.52      | 0.966  | 0.227  |
| XGBoost Regressor                                 | \`XGBoost\_Regression\`                            | 1305867.70   | 1142.75      | 0.978  | 0.449  |
| Random Forest Regressor with Best Hyperparameters | \`RandomForest\_Tuning\`                           | 1779669.13   | 1334.04      | 0.970  | 0.225  |

**Classification Models (Predicting \`emi\_eligibility\`)**

| Model Type                                                 | Run Name                                                              | Accuracy | Precision | Recall | F1-score |
| :--------------------------------------------------------- | :-------------------------------------------------------------------- | :------- | :-------- | :----- | :------- |
| Random Forest Classifier                                   | (Initial run without SMOTE/tuning - not logged with MLflow)           | 0.95     | 0.95      | 0.95   | 0.93     |
| Logistic Regression Model                                  | \`LogisticRegression\_Model\`                                         | 0.7388   | 0.8808    | 0.7388 | 0.7937   |
| Logistic Regression with SMOTE                             | \`LogisticRegression\_with\_SMOTE\`                                    | 0.7435   | 0.8808    | 0.7435 | 0.7981   |
| Random Forest Classification with Tuning and SMOTE         | \`RandomForest\_Classification with Tuning and SMOTE\`                | 0.9157   | 0.9101    | 0.9157 | 0.9127   |
| Random Forest Classification (Normal)                      | \`RandomForest\_Classification\_Normal\`                               | 0.9266   | 0.9199    | 0.9266 | 0.9071   |
| XGBoost Classification (Normal)                            | \`XGBoost\_Classification\_Normal\`                                    | 0.9341   | 0.9080    | 0.9341 | 0.9134   |
| Random Forest Classification with Tuning and SMOTE         | \`RandomForest\_Classification with Tuning and SMOTE\` (Resampled Data) | 0.9610   | 0.9614    | 0.9610 | 0.9610   |
| Final Random Forest Classification with Tuning and SMOTE | \`Final RandomForest\_Classification with Tuning and SMOTE\`          | 0.9610   | 0.9614    | 0.9610 | 0.9610   |

**Key Observations:**

*   For the **Regression Task (max\_monthly\_emi)**, both **Random Forest Regressor** and **XGBoost Regressor** models achieved high R² scores (above 0.96), indicating they explain a large portion of the variance in the target variable. The XGBoost Regressor with default parameters (\`XGBoost\_Regression\`) appears to have the slightly better performance based on RMSE and R².
*   For the **Classification Task (emi\_eligibility)**, the **Random Forest Classifier** models, especially those trained with **SMOTE** to handle class imbalance, show strong performance. The runs using SMOTE on the entire dataset before splitting (\`RandomForest\_Classification with Tuning and SMOTE\` and \`Final RandomForest\_Classification with Tuning and SMOTE\`) achieved the highest accuracy, precision, recall, and F1-score, demonstrating their effectiveness in predicting EMI eligibility across all classes, including the minority ones.

This summary highlights that the Random Forest and XGBoost algorithms are well-suited for this dataset, with the Random Forest Classifier trained with SMOTE being the best performer for the classification task and the XGBoost Regressor showing strong results for the regression task.

## Summary and Findings

This project aimed to build a financial risk assessment platform for EMI prediction and calculation. The key steps involved data cleaning, exploratory data analysis (EDA), model development for both classification (EMI eligibility) and regression (maximum monthly EMI), and integration with MLflow for tracking.

**Data Cleaning and EDA:**
- Initial data loading revealed mixed data types and missing values in several columns (\`monthly\_rent\`, \`bank\_balance\`, \`credit\_score\`, \`education\`, \`emergency\_fund\`).
- Categorical columns had inconsistent casing and minor variations, which were cleaned.
- Numeric columns showed varying distributions and the presence of outliers as visualized through histograms and boxplots.
- Correlation analysis highlighted relationships between numeric features.

**Model Development and Evaluation:**
- **EMI Eligibility (Classification):**
    - A Random Forest Classifier was trained with and without SMOTE for handling class imbalance.
    - The model trained with SMOTE showed better performance in terms of F1-score and recall for the minority classes, indicating improved ability to identify 'High\_Risk' and 'Eligible' cases compared to the imbalanced dataset.
    - The final Random Forest Classifier with SMOTE achieved an accuracy of approximately 96.10%.
- **Maximum Monthly EMI (Regression):**
    - Linear Regression and Random Forest Regressor models were trained and evaluated.
    - The Random Forest Regressor generally outperformed Linear Regression, achieving a higher R² score (around 0.97) and lower MSE/RMSE, indicating a better fit to the data and more accurate predictions.
    - Feature importance analysis from the Random Forest Regressor highlighted key features influencing the maximum monthly EMI, such as \`emi\_eligibility\`, \`monthly\_salary\`, \`house\_type\`, and \`college\_fees\`.

**MLflow Integration:**
- MLflow was used to track different model runs, parameters, and metrics for both classification and regression tasks, providing a centralized way to manage experiments and compare model performance.

**Model Persistence:**
- The trained Random Forest models (both classifier and regressor) were saved using \`joblib\` for later deployment in the Streamlit application. Compressed versions were also saved to reduce file size.

**Streamlit App Development:**
- A basic Streamlit application structure was created to load the trained models and provide a user interface for making predictions. The application handles user input and displays the predicted EMI eligibility status and maximum safe EMI amount.

**Overall:**
The project successfully developed and evaluated machine learning models for EMI prediction and calculation, demonstrating the feasibility of building a financial risk assessment platform. The Random Forest models showed promising performance, and the integration with MLflow facilitated experiment tracking. The Streamlit application provides a user-friendly interface for leveraging these models.