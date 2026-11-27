# Run Commands

## Website
```powershell
.venv\Scripts\python.exe app.py
```
Open http://localhost:5000


## Dataset Source:
https://www.kaggle.com/datasets/desalegngeb/students-exam-scores?resource=download


## Command:
.venv\Scripts\python.exe -c "import pandas as pd; pd.read_csv('Student_data.csv')[['Gender','ParentEduc','WklyStudyHours','TestPrep','ReadingScore','WritingScore','MathScore']].to_csv('Student_data.csv', index=False)"