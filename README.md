# Traditional Machine Learning vs Nvidia's Kumo-Tabular

In this project we want to compare the performance of Kumo-Tabular with traditional machine learning models on the same tasks.

## Introduction

At the end of September 2026, Nvidia released a new family of models called Kumo, which aims to replace traditional machine learning algorithms. We use its small and large versions.

Normally we would collect and prepare the data, extract important features, tune our models, predict, evaluate and iterate again. With Kumo we can avoid the tuning part. It is a pre-trained tabular model that receives some examples of the task and, in theory, can perform very well (that is part of what we want to test). Additionally, we will compare the amount of data each model needs, the time it takes and how much it costs.

## Tasks

We evaluate this comparison in 6 different tasks, mixing binary classification, multi-class classification and regression, which are some of the most common tasks for traditional machine learning models.

| Dataset | Task | Training rows | Test set |
|---|---|---|---|
| Telco churn | Binary | 500 and 5K | Random customers |
| ACS Income | Binary | 500, 5K and 50K | People from another state |
| Human Activity Recognition | Multi-class | 500 and 5K | People who are not in training |
| Covertype | Multi-class | 500, 5K and 50K | Random rows |
| Bike Sharing | Regression | 500 and 5K | The last months |
| NYC taxi duration | Regression | 500, 5K and 50K | Trips from the next month |

> *Important: The preparation and the splits of each dataset are the same for all the models, to keep the comparison as fair as possible.*

> *Note: To avoid data leakage, the test rows are never used to train or tune, and we remove the columns that we wouldn't know at the moment of the prediction. Scaling, encoding and filling missing values are learned only from the training rows.*

## Models to be Compared

| Model | Where | Tuned |
|---|---|---|
| Linear / logistic regression | CPU | Small grid on regularization |
| Random forest | CPU | Yes |
| XGBoost | CPU | Yes |
| LightGBM | CPU | Yes, and also reported with defaults |
| Kumo Small (28M parameters) | GPU | No, 8 estimators |
| Kumo Large (215M parameters) | GPU | No, 8 estimators |

- **Seeds:** every model runs with 5 seeds. Each seed chooses different training rows, and the test set is always the same.
- **Tuning budget:** 30 minutes per dataset and training size, split equally between random forest, XGBoost and LightGBM.
- **Tune on seed 0**, then reuse those settings on the other seeds.
- **How Kumo works:** no weight updates. The labeled rows are read once as context and reused in every prediction.

## Metrics

| Task | Main metric | Also report |
|---|---|---|
| Binary | Log-loss | AUC, F1, precision, recall |
| Multi-class | Log-loss | One-vs-rest AUC, macro F1, macro precision and recall |
| Regression | RMSE | MAE, R² |

We report the mean and the standard deviation over the 5 seeds. If the difference between two models is smaller than the standard deviation, we consider it a tie.

## Experiments Setup

There is one notebook per dataset, where we perform the EDA, prepare the data, run the models and evaluate them. The functions that all of them need are in `src/` and are imported in each notebook.

The notebooks run in Google Colab: the traditional models with a CPU runtime and Kumo with a GPU runtime. The results are saved in Google Drive after each run, so if something fails we can continue from there.

> *Note: If you run them in another platform or environment, they may require some adaptation.*
