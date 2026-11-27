"""
Student Performance Predictor (Pass / Fail) - web app.

Run:   python app.py      then open http://localhost:5000

When the app starts it repeats the steps of student_performance.ipynb on
Student_data.csv (cleaning, outlier clipping, encoding, scaling), trains the
7 classification algorithms, picks the one with the best cross validation
F1 score for the Fail class (takes about half a minute), and uses it to
predict whether a student will pass Math (pass mark = 40).
"""
import os

import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Machine learning (same steps as student_performance.ipynb)
# ---------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Student_data.csv")
PASS_MARK = 40

print("Training models from Student_data.csv ...")

# load & clean: drop null values and duplicate rows
df = pd.read_csv(DATASET_PATH)
df = df[['Gender', 'ParentEduc', 'WklyStudyHours', 'TestPrep', 'ReadingScore', 'WritingScore', 'MathScore']]
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
n_students = len(df)

# feature creation: Fail -> 1, Pass -> 0
df['Result'] = df['MathScore'].apply(lambda x: 1 if x < PASS_MARK else 0)

# outliers: clip with IQR
for col in ['ReadingScore', 'WritingScore']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

# encoding
gender_encoder = LabelEncoder()
df['Gender'] = gender_encoder.fit_transform(df['Gender'])
testprep_encoder = LabelEncoder()
df['TestPrep'] = testprep_encoder.fit_transform(df['TestPrep'])
education_encoder = OrdinalEncoder(categories=[["some high school", "high school", "some college",
                                                "associate's degree", "bachelor's degree", "master's degree"]])
df['ParentEduc'] = education_encoder.fit_transform(df[['ParentEduc']])
hours_encoder = OrdinalEncoder(categories=[['< 5', '5 - 10', '> 10']])
df['WklyStudyHours'] = hours_encoder.fit_transform(df[['WklyStudyHours']])

# X / y, train-test split, scaling
X = df.drop(['MathScore', 'Result'], axis=1)
y = df['Result']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_scaled = StandardScaler().fit_transform(X)

# models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(criterion='entropy', max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_features=3, bootstrap=True, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=42),
    "SVC": SVC(kernel='rbf', random_state=42),
}

# cross validation (F1 of the Fail class) + test accuracy for every model
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
comparison = []
for name, model in models.items():
    print(f"  {name} ...")
    cv_f1 = cross_val_score(model, X_scaled, y, cv=skf, scoring='f1').mean()
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    comparison.append({"model": name, "accuracy": round(accuracy, 4), "f1": round(cv_f1, 4)})

comparison.sort(key=lambda row: row["f1"], reverse=True)
best_name = comparison[0]["model"]
best_model = models[best_name]
best_f1 = comparison[0]["f1"]
print(f"Using best model: {best_name} (cross validation F1 for Fail = {best_f1})")


def predict(student):
    """Return ('Pass' or 'Fail', chance of passing in % or None) for one student."""
    data = pd.DataFrame([student])
    data['Gender'] = gender_encoder.transform(data['Gender'])
    data['TestPrep'] = testprep_encoder.transform(data['TestPrep'])
    data['ParentEduc'] = education_encoder.transform(data[['ParentEduc']])
    data['WklyStudyHours'] = hours_encoder.transform(data[['WklyStudyHours']])
    data = scaler.transform(data[X.columns])

    label = 'Fail' if best_model.predict(data)[0] == 1 else 'Pass'
    chance = None
    if hasattr(best_model, "predict_proba"):
        chance = round(float(best_model.predict_proba(data)[0][0]) * 100, 1)   # column 0 = Pass
    return label, chance


# ---------------------------------------------------------------------------
# Web app
# ---------------------------------------------------------------------------
app = Flask(__name__)


# Dropdown choices: (value in the dataset, label shown on the page)
CHOICES = {
    "Gender": [("female", "Female"), ("male", "Male")],
    "ParentEduc": [
        ("some high school", "Some High School"),
        ("high school", "High School"),
        ("some college", "Some College"),
        ("associate's degree", "Associate's Degree"),
        ("bachelor's degree", "Bachelor's Degree"),
        ("master's degree", "Master's Degree"),
    ],
    "WklyStudyHours": [("< 5", "Less than 5 hours"), ("5 - 10", "5 to 10 hours"), ("> 10", "More than 10 hours")],
    "TestPrep": [("none", "Not Taken"), ("completed", "Completed")],
}

LABELS = {
    "Gender": "Gender",
    "ParentEduc": "Level of Education (parents)",
    "WklyStudyHours": "Preparation Time (weekly study)",
    "TestPrep": "Test Preparation Course",
}


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Student Pass / Fail Predictor</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; padding: 32px 16px;
    font-family: "Segoe UI", system-ui, sans-serif; color: #1f2937;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  .card {
    max-width: 760px; margin: 0 auto; background: #fff;
    border-radius: 16px; padding: 32px; box-shadow: 0 20px 50px rgba(0,0,0,.2);
  }
  h1 { margin: 0 0 6px; font-size: 1.8rem; text-align: center; }
  .subtitle { text-align: center; color: #6b7280; margin: 0 0 18px; }
  .stats { display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin-bottom: 24px; }
  .badge { background: #eef2ff; color: #4338ca; padding: 6px 12px; border-radius: 999px; font-size: .85rem; font-weight: 600; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  label { display: block; font-weight: 600; font-size: .9rem; margin-bottom: 6px; }
  select, input {
    width: 100%; padding: 10px 12px; font-size: 1rem;
    border: 2px solid #e5e7eb; border-radius: 10px; background: #fff;
  }
  select:focus, input:focus { outline: none; border-color: #667eea; }
  button {
    margin-top: 24px; width: 100%; padding: 14px; font-size: 1.05rem; font-weight: 700;
    color: #fff; border: 0; border-radius: 10px; cursor: pointer;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  button:hover { opacity: .92; }
  .result { margin-top: 28px; text-align: center; padding: 24px; border-radius: 12px; }
  .result.pass { background: #f0fdf4; border: 2px solid #22c55e; }
  .result.fail { background: #fef2f2; border: 2px solid #ef4444; }
  .verdict { font-size: 3rem; font-weight: 800; }
  .pass .verdict { color: #15803d; }
  .fail .verdict { color: #b91c1c; }
  .error { margin-top: 24px; padding: 14px 16px; border-radius: 10px; background: #fef2f2; color: #b91c1c; border-left: 4px solid #dc2626; }
  table { width: 100%; border-collapse: collapse; margin-top: 28px; font-size: .9rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; }
  th { color: #6b7280; font-weight: 600; }
  tr.best td { font-weight: 700; color: #4338ca; }
  .note { color: #6b7280; font-size: .8rem; margin-top: 8px; }
  @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } .card { padding: 22px; } }
</style>
</head>
<body>
<div class="card">
  <h1>🎓 Student Pass / Fail Predictor</h1>
  <p class="subtitle">Predicts whether a student will pass Math (pass mark {{ pass_mark }})</p>
  <div class="stats">
    <span class="badge">Model: {{ model_name }}</span>
    <span class="badge">CV F1 (Fail) = {{ "%.2f"|format(f1) }}</span>
    <span class="badge">{{ "{:,}".format(n_students) }} students</span>
  </div>

  <form method="post" action="/predictdata">
    <div class="grid">
      {% for field, options in choices.items() %}
      <div>
        <label for="{{ field }}">{{ labels[field] }}</label>
        <select id="{{ field }}" name="{{ field }}" required>
          <option value="" disabled {% if not form.get(field) %}selected{% endif %}>Select...</option>
          {% for value, text in options %}
          <option value="{{ value }}" {% if form.get(field) == value %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
      <div>
        <label for="ReadingScore">Reading Marks (0-100)</label>
        <input id="ReadingScore" name="ReadingScore" type="number" min="0" max="100" value="{{ form.get('ReadingScore', '') }}" required>
      </div>
      <div>
        <label for="WritingScore">Writing Marks (0-100)</label>
        <input id="WritingScore" name="WritingScore" type="number" min="0" max="100" value="{{ form.get('WritingScore', '') }}" required>
      </div>
    </div>
    <button type="submit">Predict Result</button>
  </form>

  {% if error %}
  <div class="error">{{ error }}</div>
  {% endif %}

  {% if result %}
  <div class="result {{ result|lower }}">
    <div>Predicted Math Result</div>
    <div class="verdict">{{ result|upper }}</div>
    {% if chance is not none %}<div>Chance of passing: {{ chance }}%</div>{% endif %}
  </div>
  {% endif %}

  <table>
    <tr><th>Algorithm</th><th>Test Accuracy</th><th>Cross Validation F1 for Fail (higher is better)</th></tr>
    {% for row in comparison %}
    <tr class="{{ 'best' if row.model == model_name else '' }}">
      <td>{{ row.model }}</td><td>{{ row.accuracy }}</td><td>{{ row.f1 }}</td>
    </tr>
    {% endfor %}
  </table>
  <p class="note">Only about 4% of students fail, so models are ranked by the 5-fold cross validation F1 score for the Fail class, not by accuracy.</p>
</div>
</body>
</html>
"""


def page(result=None, chance=None, error=None, form=None):
    return render_template_string(
        PAGE,
        result=result,
        chance=chance,
        error=error,
        form=form or {},
        choices=CHOICES,
        labels=LABELS,
        comparison=comparison,
        model_name=best_name,
        f1=best_f1,
        n_students=n_students,
        pass_mark=PASS_MARK,
    )


@app.route("/")
def index():
    return page()


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return page()

    form = request.form
    try:
        student = {field: form[field] for field in CHOICES}
        student["ReadingScore"] = float(form["ReadingScore"])
        student["WritingScore"] = float(form["WritingScore"])
        result, chance = predict(student)
        return page(result=result, chance=chance, form=form)
    except (KeyError, ValueError):
        return page(error="Could not make a prediction. Please fill in every field correctly and try again.", form=form)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
