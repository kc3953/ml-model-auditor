"""Route support tickets to one of four teams. Classes are roughly equal in size."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

tickets = pd.read_csv("tickets.csv")
text_train, text_test, team_train, team_test = train_test_split(
    tickets["text"], tickets["team"], stratify=tickets["team"], test_size=0.25, random_state=3
)
pipe = Pipeline([("tfidf", TfidfVectorizer(min_df=3)), ("svm", LinearSVC())])
search = GridSearchCV(pipe, {"svm__C": [0.1, 1, 10]}, scoring="f1_macro", cv=5)
search.fit(text_train, team_train)
print("Best CV macro F1", search.best_score_)
print(classification_report(team_test, search.predict(text_test)))
