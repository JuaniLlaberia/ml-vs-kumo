# Traditional Machine Learning vs Nvidia's Kumo-Tabular

In this project we want to compare the performance of Kumo-Tabular with traditional machine learning models on the same tasks.

## Introduction

At the end of September 2026, Nvidia released a new family of models called Kumo, which aims to replace traditional machine learning algorithms. We use its small and large versions.

Normally we would collect and prepare the data, extract important features, tune our models, predict, evaluate and iterate again. With Kumo we can avoid the tuning part. It is a pre-trained tabular model that receives some examples of the task and, in theory, can perform very well (that is part of what we want to test). Additionally, we will compare the amount of data each model needs, the time it takes and how much it costs.

## Results

With the same 5K training rows, Kumo predicts better than the best traditional model in most of the datasets. The score is the log-loss in classification and the RMSE in regression, so lower is better.

| Dataset | Best traditional | Kumo Small | Kumo Large | Winner |
|---|---|---|---|---|
| Telco churn | 0.421 (random forest) | 0.407 | **0.406** | Kumo |
| ACS Income | 0.438 (LightGBM) | 0.430 | **0.429** | Tie |
| Human Activity Recognition | 0.171 (linear) | **0.078** | 0.087 | Kumo |
| Covertype | 0.545 (LightGBM) | 0.386 | **0.370** | Kumo |
| Bike Sharing | 67.8 (LightGBM) | **58.7** | 74.8 | Kumo Small |
| NYC taxi duration | 6.96 (LightGBM) | 6.53 | **6.44** | Kumo |

> *Note: The best traditional model is chosen with the validation score, not with the test set. In Human Activity Recognition and Telco another traditional model was better in the test, but Kumo still wins against it.*

![Score of each model with each training size](images/scores-by-training-size.png)

- **Quality:** Kumo is the winner, and without any tuning. With only 500 rows it wins in the 6 datasets.
- **Cost and speed:** traditional ML is the winner. To predict one row, Kumo needs a GPU and between 0.3 and 0.7 seconds. The chosen traditional models need less than 0.1 seconds on CPU.
- **More data:** with 50K rows the traditional models reach or pass Kumo with 5K. We couldn't run Kumo with 50K rows, because it didn't fit in the RAM of the free Colab.

The full analysis, with the costs, the limitations and the conclusion, is in the [final comparison](notebooks/final-comparison.ipynb).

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

> *Note: Only the traditional models use 50K rows. Kumo uses 500 and 5K.*

> *Important: The preparation and the splits of each dataset are the same for all the models, to keep the comparison as fair as possible.*

> *Note: The goal is to compare the traditional models with Kumo, not to get the best possible score in each dataset. That's why the feature engineering is simple, and all the models use the same features.*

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
- **Tuning budget:** a maximum of 10 minutes per model, for each dataset and training size. We try the default settings first and then random combinations, until the time is over or there are no more to try. The linear model has only 6 combinations, so it finishes much earlier.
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

| Notebook | What it does |
|---|---|
| [smoke-test](notebooks/smoke-test.ipynb) | Checks that Kumo works on the GPU |
| [telco-experiment](notebooks/telco-experiment.ipynb) | Telco churn |
| [acs-income-experiment](notebooks/acs-income-experiment.ipynb) | ACS Income |
| [human-activity-experiment](notebooks/human-activity-experiment.ipynb) | Human Activity Recognition |
| [covertype-experiment](notebooks/covertype-experiment.ipynb) | Covertype |
| [bike-sharing-experiment](notebooks/bike-sharing-experiment.ipynb) | Bike Sharing |
| [nyc-taxi-experiment](notebooks/nyc-taxi-experiment.ipynb) | NYC taxi duration |
| [final-comparison](notebooks/final-comparison.ipynb) | Joins all the results: quality, time, cost and conclusion |

The scores, the times and the best settings of all our runs are in `results/`, so the final comparison can run without training anything.

The notebooks run in Google Colab: the traditional models with a CPU runtime and Kumo with a T4 GPU. The results are saved in Google Drive after each run, so if something fails we can continue from there.

> *Note: If you run them in another platform or environment, they may require some adaptation.*

To run an experiment:

1. Open the notebook of the dataset in Google Colab.
2. Run it with a CPU runtime to train the traditional models.
3. Change to a GPU runtime and run it again from the start, to run Kumo.
