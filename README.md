# svm1

ML assignment 4 - multiclass SVM with RBF kernel, trained with 5 optimizers

## data
Weather Type Classification from kaggle (nikhil7280/weather-type-classification)
- 13200 rows, 10 features + target
- 4 classes: Rainy, Sunny, Cloudy, Snowy (3300 each, balanced)
- no missing values, no duplicates
- has some outliers on purpose, i removed them with IQR -> 11586 rows (still balanced)

## what i did
- one hot encoding for Cloud Cover, Season, Location
- train/test split 80/20 (random_state=42) + StandardScaler
- RBF kernel using RBFSampler (gamma=0.05, 500 features) so i can train it with gradient descent
- multiclass svm = one vs rest, hinge loss + L2 regularization
- same setup in all notebooks, only the optimizer changes

## notebooks
| notebook | optimizer |
|---|---|
| notebook1-gd.ipynb | Gradient Descent |
| notebook2-sgd.ipynb | Stochastic GD |
| notebook3-minibatch.ipynb | Mini-Batch GD |
| notebook4-rmsprop.ipynb | RMSprop |
| notebook5-adam.ipynb | Adam |

## results (test set)
| optimizer | accuracy | precision | recall | f1 | final loss |
|---|---|---|---|---|---|
| GD | 0.956 | 0.9565 | 0.9567 | 0.9564 | 0.1098 |
| SGD | 0.9482 | 0.9487 | 0.949 | 0.9487 | 0.1153 |
| Mini-Batch | 0.9405 | 0.9409 | 0.9413 | 0.9408 | 0.1304 |
| RMSprop | 0.9577 | 0.9583 | 0.9584 | 0.9581 | 0.1081 |
| Adam | 0.9577 | 0.9583 | 0.9584 | 0.9582 | 0.1084 |

sklearn SVC with rbf kernel got 0.9707 (just to check my results make sense)

RMSprop and Adam got the best results and lowest loss. Snowy is the easiest class, Cloudy and Rainy get mixed up sometimes.
