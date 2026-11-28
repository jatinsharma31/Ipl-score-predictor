# IPL Score Predictor

I built this project to explore how machine learning can be used to predict the final score of an IPL innings using the match situation at a given point.

The idea is simple: enter the batting and bowling teams, current score, overs, wickets and recent performance, and the application estimates where the innings might finish.

The project uses Python and Scikit-learn for model training, with Streamlit for the interactive interface.

## What does it do?

- Predicts the expected final score of an IPL innings.
- Allows users to select batting and bowling teams.
- Takes current match conditions as input.
- Considers runs and wickets from the last five overs.
- Compares Linear Regression and Random Forest.
- Displays model evaluation results.
- Shows which features have the most influence on predictions.

## How I approached the problem

I started by preparing the IPL match data and creating features that describe the situation during an innings.

Instead of using only the current score and overs, I also included wickets lost, current run rate and performance during the last five overs.

The model uses nine input features:

**Numerical features**
- Innings
- Over number
- Current score
- Wickets lost
- Current run rate
- Runs in the last five overs
- Wickets in the last five overs

**Team information**
- Batting team
- Bowling team

The target variable is `total_score`, which represents the final innings score.

## Model Training

I experimented with two regression algorithms:

1. Linear Regression
2. Random Forest Regressor

Before training, I cleaned the dataset, handled missing values and encoded the team names using One-Hot Encoding.

I used `GroupShuffleSplit` with match IDs to divide the data into training and testing sets (80:20). This helps prevent records from the same match from appearing in both sets.

For Random Forest, I used 300 estimators, a maximum depth of 15 and a minimum of 2 samples per leaf.

I compared both models using MAE, RMSE and R² score.

## Results

Here are the results from my current model evaluation:

| Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 15.46 | 15.05 |
| RMSE | 20.88 | 20.92 |
| R² Score | 0.5819 | 0.5804 |

I selected Random Forest because it produced the lowest MAE.

Interestingly, Linear Regression performed slightly better on RMSE and R². This made the model comparison more interesting because the best model can depend on which evaluation metric is prioritized.

## Application

![IPL Score Predictor Dashboard](screenshots/ipl-dashboard.png)

![IPL Score Prediction Result](screenshots/prediction_results.png)

I used Streamlit to build a dashboard where users can enter match details and get a score prediction.

The dashboard includes:
- Match and team selection
- Current innings information
- Predicted final score
- Additional runs projected
- Model performance comparison
- Feature importance chart

The application uses the saved trained model, so users don't need to train it every time they use the dashboard.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
IPL_Score_Predictor/
│
├── data/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── screenshots/
│
├── src/
│   ├── inspect_data.py
│   ├── combine_matches.py
│   ├── build_features.py
│   └── train_model.py
│
├── app.py
├── requirements.txt
└── .gitignore
```

## Things I would like to improve

There is still room to improve this project. Some things I would like to work on next are:

- Experimenting with more machine learning algorithms.
- Improving prediction accuracy through feature engineering and hyperparameter tuning.
- Adding live match data instead of manually entering match conditions.
- Exploring ball-by-ball predictions.



[GitHub Profile](https://github.com/jatinsharma31)