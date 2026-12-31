import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report

df = pd.read_csv("SMSSpamCollection/SMSSpamCollection", sep="\t", names=["label", "message"], quoting=3)

# Keep 20% of messages aside to test on
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# Turn text into numbers, then train
model = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=0.1))
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test)))

# Try your own messages
while True:
    text = input("Type a message (or q to quit): ")
    if text == "q":
        break
    print("Prediction:", model.predict([text])[0])