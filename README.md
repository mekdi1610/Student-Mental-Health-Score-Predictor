# Student Mental Health Score Predictor

This project takes a trained model from the notebook and puts it on the web. Fill in a student's social media habits, sleep, study time, and stress, and the app predicts a mental health score.

The model is a Random Forest. FastAPI serves it, and the frontend is HTML, CSS, and JavaScript on the same app.

## What it does

1. The page loads from FastAPI.
2. The form sends the inputs to `POST /predict`.
3. FastAPI checks the data with Pydantic.
4. The saved pipeline preprocesses the row and returns a score.

The page and the API run on the same server, so CORS does not need to be configured.

## Results

30% of the data was held out for testing (`random_state=42`).

| Metric | Value |
| --- | --- |
| R² | 0.878 |
| MAE | 0.347 |
| RMSE | 0.463 |

The score in the dataset is roughly between 3 and 10. On average the model is off by about 0.35 points.

## How the model was trained

The notebook is `ML_Project.ipynb`. `train.py` repeats the same training steps so the saved model can be rebuilt.

1. Load the CSV (5,000 rows) and drop duplicates. 4,998 rows are left.
2. Clip negative `Physical_Activity_Hours` to 0. The raw file had a few impossible values like `-0.4`.
3. `Country` has 111 values, so the top 10 are kept and the rest are grouped as `Other`.
4. Preprocess each column type differently:
   - `Study_Hours` is skewed, so it goes through `log1p` and then scaling
   - the other numeric columns are scaled
   - `Stress_Level` is ordinal: Low < Medium < High < Very High
   - the other categories are one-hot encoded
5. Train a Random Forest regressor.
6. Save the whole pipeline, not just the model. That way the API can call `.predict()` on raw input.

Linear Regression and Random Forest were compared in the notebook. Random Forest did better on the test set, so that is the model that was saved.

## Project structure

```text
.
├── app/
│   ├── main.py          FastAPI routes and model loading
│   └── schemas.py       request and response schemas
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   └── test_api.py
├── ML_Project.ipynb     EDA and model comparison
├── train.py             rebuilds model.pkl
├── model.pkl            saved pipeline
├── requirements.txt
├── render.yaml
└── README.md
```

## Run locally

Python 3.12 is recommended.

### Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload --reload-dir app --reload-dir static --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload --reload-dir app --reload-dir static --host 127.0.0.1 --port 8000
```

Then open:

- App: http://127.0.0.1:8000
- Docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Model info: http://127.0.0.1:8000/meta

`model.pkl` is already in the repo, so `python train.py` is only needed to retrain.

## API

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`

```json
{
  "Age": 21,
  "Gender": "Male",
  "Country": "Canada",
  "Academic_Level": "Undergraduate",
  "Most_Used_Platform": "Instagram",
  "Purpose_Of_Use": "Entertainment",
  "Avg_Daily_Usage_Hours": 4.6,
  "Daily_Unlocks": 166,
  "Study_Hours": 4.0,
  "Physical_Activity_Hours": 1.8,
  "Sleep_Hours_Per_Night": 6.7,
  "Stress_Level": "Medium"
}
```

Example response:

```json
{
  "predicted_mental_health_score": 6.76,
  "confidence": 0.647,
  "uncertainty": 0.545,
  "typical_error": 0.347,
  "band": "moderate",
  "note": "The predicted score sits near the middle of the dataset scale."
}
```

If the input is wrong, FastAPI returns 422 and the model never runs. A negative age is a quick way to check that.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":-5,"Gender":"Male","Country":"Canada","Academic_Level":"Undergraduate","Most_Used_Platform":"Instagram","Purpose_Of_Use":"Entertainment","Avg_Daily_Usage_Hours":4.6,"Daily_Unlocks":166,"Study_Hours":4.0,"Physical_Activity_Hours":1.8,"Sleep_Hours_Per_Night":6.7,"Stress_Level":"Medium"}'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy on Render

1. Push this repo to GitHub. Include `model.pkl`. Do not commit `.venv`.
2. Create a new Web Service on Render and connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Health check path: `/health`

The start command has to use `$PORT`. Render picks the port when the app starts.

On the free tier the service sleeps when nobody is using it. The first request after that can take 30-50 seconds.

`render.yaml` is included for Blueprint deploys.

## Limitations

- The training data only has ages 18-24. The form accepts other ages, but those predictions are outside what the model actually saw.
- Rare countries get grouped into `Other`, same as training.
- Confidence here means the trees in the forest mostly agreed. It is not a medical probability.
- This dataset shows patterns, not proof that social media causes a change in mental health.

## Stack

- Python, pandas, scikit-learn
- FastAPI, Pydantic, Uvicorn
- HTML, CSS, JavaScript
- Render

## License

MIT. See [LICENSE](LICENSE).
