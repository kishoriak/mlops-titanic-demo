# MLOps demo: Titanic, RandomForest and GitHub Actions

The complete explanation is in the Word file *MLOps Demo Guide*.

```
pip install -r requirements.txt
python src/train.py            # train
pytest                         # test
python src/check_quality.py    # quality gate
python src/batch_predict.py    # batch prediction
python src/monitor.py data/new_drift.csv    # drift detection
uvicorn api:app --app-dir src  # real-time service: http://127.0.0.1:8000/docs
```

| Workflow | Starts | Does |
|---|---|---|
| 1 - CI | push, pull request | test, train, quality gate |
| 2 - Release | tag `v*` | Docker image, release with the model |
| 3 - Batch | button | predicts a file with many passengers |
| 4 - Monitoring | button | finds drift, creates an issue |

Data: `titanic.csv` from https://github.com/mwaskom/seaborn-data
