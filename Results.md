
# Predict maintenance cost

## Baseline model : average of maintenance cost across all dataset
RMSE = 52.14
MAE = 38.82

## Test with XGBoost 
model__maintenance_xgboost_no_cartype

model = xgb_pipe_V1_nocartype
MSE = 232.87
RMSE = 15.26
MAE = 10.71


11/08/2025
UPDATED WITH ALL DATASET AFTER CORRECTION

## Baseline model : average of maintenance cost across all dataset
RMSE = 48
MAE = 35

## Test with XGBoost 
model__maintenance_xgboost_topcols

model = xgb_pipe_V1_topcols
RMSE = 15.42
MAE = 10.9


# Added new features 
## Test with XGBoost 
model__maintenance_xgboost_topcols

model = xgb_pipe_V1_topcols
RMSE = 11.5
MAE = 7.4


model = mlp_model_V1
MAE = 6.4