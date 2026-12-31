# SMS Spam Classifier

Predicts whether a text message is spam or ham, using TF-IDF and Naive Bayes.

## Data
SMS Spam Collection from the UCI Machine Learning Repository (5,574 messages).

## Results
Lowering Naive Bayes alpha from 1.0 to 0.1 raised spam recall from 0.72 to 0.88, with precision of 0.99.

5-fold cross-validation on the training data (alpha 0.1): accuracy 0.98, macro precision 0.99, macro recall 0.94.

## How to run
1. Download the data and extract it into a folder called SMSSpamCollection
2. pip install pandas scikit-learn
3. python model.py
