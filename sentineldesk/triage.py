"""TF-IDF + logistic regression triage baseline, with temperature-calibrated confidences."""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from sentineldesk.calibration import load_temperatures, temper
from sentineldesk.data import ROOT, TARGETS, ticket_text

MODEL_PATH = ROOT / "models" / "triage_baseline.joblib"


def texts(df):
    return [ticket_text(s, b) for s, b in zip(df["subject"], df["body"])]


class BaselineTriager:
    def __init__(self):
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True)),
        ])
        self.models = {}

    def fit(self, df):
        X = self.vectorizer.fit_transform(texts(df))
        for target in TARGETS:
            mask = df[target].notna().to_numpy()   # skip missing labels (e.g. type)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)
            clf.fit(X[mask], df[target][mask])
            self.models[target] = clf
        return self

    def predict_proba(self, df, calibrated=True):
        X = self.vectorizer.transform(texts(df))
        temps = load_temperatures() if calibrated else {}
        return {t: (m.classes_, temper(m.predict_proba(X), temps.get(t))) for t, m in self.models.items()}

    def predict(self, subject, body):
        X = self.vectorizer.transform([ticket_text(subject, body)])
        temps = load_temperatures()
        result = {}
        for t, m in self.models.items():
            probs = temper(m.predict_proba(X), temps.get(t))[0]
            best = probs.argmax()
            result[t] = {"label": str(m.classes_[best]), "confidence": float(probs[best]),
                         "probs": {str(c): float(p) for c, p in zip(m.classes_, probs)}}
        return result

    def save(self, path=MODEL_PATH):
        path.parent.mkdir(exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH):
        return joblib.load(path)
