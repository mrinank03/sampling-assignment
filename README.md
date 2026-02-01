# Sampling Assignment – Credit Card Fraud Detection

This project demonstrates handling class imbalance using various sampling techniques and evaluating five lightweight machine learning models to detect credit card fraud.

## Dataset
**Credit Card Fraud Dataset**
[https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv](https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv)

Place the dataset file as:
`data/creditcard.csv`

## Project Objective
The value of default transactions in the dataset is extremely low compared to the non-default transactions, leading to a highly imbalanced dataset. The objective of this project is to apply oversampling and undersampling techniques to balance the dataset and evaluate the performance of different machine learning models.

## Sampling Techniques Used
The following sampling techniques were applied (on training data only) to handle class imbalance:
1.  **RandomUnderSampler (RUS)** - Random Undersampling
2.  **RandomOverSampler (ROS)** - Random Oversampling
3.  **SMOTE** - Synthetic Minority Over-sampling Technique
4.  **ADASYN** - Adaptive Synthetic Sampling
5.  **SMOTEENN** - Combine SMOTE and Edited Nearest Neighbours

## Models Used
The balanced datasets were evaluated using the following five machine learning models:
1.  Logistic Regression
2.  Random Forest
3.  Gradient Boosting
4.  Support Vector Classifier (SVC)
5.  K-Nearest Neighbors (KNN)

## How to Run

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the notebook:
    ```bash
    jupyter notebook
    ```
    Open `notebooks/sampling.ipynb` and run the cells.

3.  Outputs:
    - Results CSV: `results/results_all.csv`
    - Accuracy Plot: `results/accuracy_heatmap.png`

## Results Table

The following table summarizes the accuracy achieved by each model with different sampling techniques:

| Model | Sampling1 (ROS) | Sampling2 (SMOTE) | Sampling3 (RUS) | Sampling4 (ADASYN) | Sampling5 (SMOTEENN) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M1 (Logistic Regression)** | 0.9097 | 0.9226 | 0.6000 | 0.9226 | 0.9032 |
| **M2 (Random Forest)** | 0.9871 | 0.9871 | 0.5419 | 0.9935 | 0.9871 |
| **M3 (Gradient Boosting)** | 0.9935 | 0.9871 | 0.3742 | 0.9935 | 0.9871 |
| **M4 (SVC)** | 0.9548 | 0.9613 | 0.5226 | 0.9613 | 0.9548 |
| **M5 (KNN)** | 0.9677 | 0.9226 | 0.6903 | 0.9226 | 0.9161 |

*(Accuracy values are based on the test set)*

### Accuracy Heatmap
![Accuracy Heatmap](results/accuracy_heatmap.png)

## Results Summary & Conclusion

- **Oversampling based techniques** (SMOTE, Random Oversampling, ADASYN, SMOTEENN) consistently improved performance across most models compared to undersampling.
- **Random Undersampling (RUS)** resulted in significant loss of information, leading to poor accuracy (~37-69%) across all models.
- **Random Forest** and **Gradient Boosting** combined with oversampling techniques (such as ADASYN and ROS) achieved the highest accuracy efficiently (~99%).

### Conclusion
For this dataset, oversampling techniques are superior to undersampling. Tree-based models like Random Forest and Gradient Boosting are most effective in handling the imbalanced data when paired with SMOTE or ADASYN.
