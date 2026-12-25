# Solar Power Forecaster (Project 3: PyTorch + MLflow)

## Run
    pip install -r requirements.txt
    python train.py          # about 5 to 20 minutes on CPU
    mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
    streamlit run app.py     # second terminal
    python demo.py           # batch shapes + predictions from the logged model

The task: use what is known at hour t to predict sunlight (W/m2) at hour t+1. Project 1 data has no power column, so power is estimated as size x sunlight/1000 x 0.8.

## 1. Data and model (data.py, model.py)
- Dataset returns one (15 features, 1 target) pair. DataLoader makes batches and shuffles training only.
- Split by time: train 2020-2022 (135,523 rows), validation 2023 (45,170), test 2024 (45,277). A random split would leak the future.
- Daylight rows only (yesterday's clear-sky value > 0), because night zeros make scores look too good.
- Shapes with the best model, batch 256: [256,15] -> scale -> [256,15] -> Linear [256,64] -> ReLU, Dropout -> Linear [256,64] -> ReLU, Dropout -> Linear [256,1]. Target is [256,1].
- Loss: MSE, because this is regression and large misses should cost more. It is computed on W/m2 divided by 1000.
- Scaling mean and std come from training data only and are stored inside the model.

## 2. Training loop (train.py, fit)
zero_grad clears old gradients (PyTorch adds them up otherwise). Forward predicts. Loss measures error. backward computes gradients. step updates weights.
model.eval() turns dropout off. torch.no_grad() stops gradient tracking, saving memory and time. They do different jobs, so both are used.

## 3. Tuning (Optuna, 15 trials, up to 10 epochs, early stopping patience 3)
| Setting | Range | Why | Best |
|---|---|---|---|
| lr | 0.0001-0.01 (log) | usual range for Adam, spans 100x | 0.00191 |
| layers | 1-3 | table data rarely needs more | 2 |
| units | 32, 64, 128 | small to medium | 64 |
| dropout | 0-0.3 | none to moderate | 0.019 |
| batch_size | 128, 256, 512 | fast on CPU | 256 |

Best trial: 11, validation loss 0.001052.

## 4. MLflow
In the UI open experiment solar_forecaster: two baselines, overfit_demo, optuna_search (expand it for the trials) and final_model. Select runs and press Compare. final_model holds the parameters, test metrics, loss curve and summary. The model itself is listed under Logged models (MLflow 3), not in the artifact folder.
Live prediction is the Forecast tab. In code: mlflow.pytorch.load_model(model_uri), with model_uri from outputs/summary.json.

## 5. Results (test year 2024)
- Neural network: MAE 18.8 W/m2, RMSE 33.6, R2 0.986.
- Same hour yesterday: MAE 63.0, RMSE 115.4.
- Overfitting (outputs/overfit_curve.png): 3x256 network, 1,000 rows, no dropout. Validation loss bottomed at 0.00157 then rose to 0.00198 while training loss fell to 0.00044.
- What was done: early stopping keeps the best-validation weights (dashed line). The final model avoids overfitting mainly because it is small (about 5,200 weights) and has 135,523 training rows. Its tuned dropout (0.019) is close to zero, so dropout played only a small part.

Limits: NASA POWER values are satellite/model estimates, not panel measurements. Your numbers may differ slightly after retraining.