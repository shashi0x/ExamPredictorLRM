# Exam qualification predictor

Linear regression model predicting competitive exam qualification likelihood based on study habits and performance.
### Features:

1. Study_hours/day
2. Sleep_hours/day
3. Screen_time/day
4. Questions_solved/day
5. Avg_freqOfA_badHabit/week
6. Junk_food/week
7. Classes_attended_last_7
8. Mock_avg of last 3 tests  

### Requirements

Python 3.x, NumPy, Pandas
CSV 
file: trainingSet.csv, testSet.csv

## Model Details

Algorithm: Gradient descent with L2 regularization  
Learning rate: 0.001  
Iterations: 8000  
Normalization: Z-score

### Output
Percentage chance of IIT admission with performance feedback.