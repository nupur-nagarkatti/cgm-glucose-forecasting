# Forecasting glucose 30 minutes ahead, and why the most accurate model isn't the most useful

People with type 1 diabetes wear continuous glucose monitors (CGMs) that read blood glucose every few minutes. A 30-minute forecast lets them act *before* a dangerous low (hypoglycaemia), for example by eating something.

This project builds 30-minute glucose forecasts and evaluates them the way a clinician would, not just by average error.

**The main finding:** the model with the lowest error, gradient boosting with 29% lower RMSE than the baseline, warned of only **6%** of new lows in advance at the obvious alarm threshold. Error metrics reward predictions that stay close to the average, which is exactly what misses rare, dangerous events. Moving the alarm threshold to 80 mg/dL raised early warnings to **52%**, with more of its alarms being real than with a simple trend-based alarm.

![Forecast example](figures/forecast_example.png)

## Data

**10 virtual adults with type 1 diabetes, 7 days each, 33,610 CGM readings**, generated with [simglucose](https://github.com/jxx123/simglucose), an open-source implementation of the **UVA/Padova T1D simulator**. The original simulator is accepted by the FDA as a substitute for preclinical animal testing of insulin-dosing algorithms. Each virtual patient has random meals, a basal-bolus insulin regimen, and a Dexcom-like CGM with realistic sensor noise, sampled every 3 minutes.

Simulated data keeps the project fully reproducible with no patient-privacy restrictions. The same code runs on real CGM datasets such as OhioT1DM, which require a data use agreement.

**Split:** for every patient, models train on days 1–5 and are tested on days 6–7, so they always predict the future from the past.

## Models

| Model | Idea |
|---|---|
| Persistence | Glucose in 30 min = glucose now. The baseline to beat. |
| Linear trend | Extrapolate the last 15 minutes' slope. Roughly what simple CGM trend arrows do. |
| Ridge regression | Linear model on 36 minutes of CGM history, rate of change, recent carbs and insulin, time of day |
| Gradient boosting | Same features, non-linear |

## Results (held-out days)

| Model | RMSE (mg/dL) | Clarke zone A | Clarke D+E (dangerous) | Early warning of new lows* | Alarms that are real |
|---|---|---|---|---|---|
| Persistence | 16.8 | 87.2% | 0.8% | 0% | 71.4% |
| Linear trend | 24.4 | 70.8% | 0.7% | 46.0% | 42.4% |
| Ridge regression | 12.8 | 93.4% | 1.2% | 3.2% | 90.5% |
| **Gradient boosting** | **11.9** | **94.8%** | 0.8% | 6.3% | 86.1% |
| Gradient boosting, alarm at 80 mg/dL | 11.9 | 94.8% | 0.8% | **51.6%** | **58.9%** |

\* *New low:* glucose is ≥ 70 mg/dL now but will be < 70 mg/dL in 30 minutes. That's the case where a forecast actually helps, and there are 126 such moments in the test set. Persistence can never warn of these, by construction.

**What this shows:**

1. **Machine learning wins on accuracy.** Gradient boosting cuts RMSE by 29% vs. persistence and puts 94.8% of forecasts in Clarke zone A, clinically accurate.
2. **Accuracy is not safety.** At the natural 70 mg/dL alarm threshold, the best-RMSE model almost never warns of a low before it starts. Squared-error training pulls predictions toward typical values.
3. **The decision threshold is a clinical choice.** Alarming when the forecast drops below 80 mg/dL gives early warning for about half of new lows, and more of those alarms are real than with the trend-based alarm (59% vs. 42%).
4. **Context helps.** Removing the meal and insulin features raises RMSE from 11.9 to 13.8 mg/dL.

Alarm threshold trade-off for gradient boosting:

| Alarm if forecast below | Lows caught | New lows caught early | Alarms that are real |
|---|---|---|---|
| 70 mg/dL | 69.1% | 6.3% | 86.1% |
| 75 mg/dL | 74.3% | 17.5% | 72.7% |
| 80 mg/dL | 85.0% | 51.6% | 58.9% |
| 85 mg/dL | 92.7% | 76.2% | 45.1% |
| 90 mg/dL | 96.4% | 88.9% | 34.5% |

Lower thresholds mean fewer false alarms. Higher thresholds mean fewer missed lows. Alarm fatigue is a real reason patients turn alerts off, so this is a genuine trade-off, not a tuning detail.

![Clarke Error Grid](figures/clarke_error_grid.png)

Full output: [`results.txt`](results.txt).

## The Clarke Error Grid

RMSE treats every 20 mg/dL error the same. Clinically, they are not the same: predicting 90 when the truth is 110 is harmless, while predicting 90 when the truth is 50 can mean a missed hypoglycaemic episode. The Clarke Error Grid (Clarke et al., 1987) divides (actual, predicted) pairs into zones by the treatment decision they would lead to:

- **A:** within 20% of actual, or both hypoglycaemic. Clinically accurate.
- **B:** off by more than 20%, but would not lead to inappropriate treatment
- **C:** would lead to unnecessary treatment
- **D:** dangerous failure to detect a high or low
- **E:** would lead to treating a low as a high, or the reverse

## Limitations

- **Simulated patients.** The simulator is well validated, but real data adds exercise, stress, illness, sensor dropouts and missed meal logs.
- **Small number of lows.** The test set has 126 new-low events, and one virtual patient accounts for about 70% of the hypoglycaemic readings in the test days. CGM readings are capped at 39 mg/dL, as on real sensors.
- **Meal and insulin features assume these are logged.** That's true for pump users, but less reliable for people on injections.

## Run it

```bash
pip install -r requirements.txt
python src/simulate.py    # ~5 minutes, writes data/cgm.csv
python src/forecast.py
```

## References

- Kovatchev et al., *In silico preclinical trials: a proof of concept in closed-loop control of type 1 diabetes*, J Diabetes Sci Technol (2009)
- Xie, *simglucose v0.2.1* (2018), https://github.com/jxx123/simglucose
- Clarke et al., *Evaluating clinical accuracy of systems for self-monitoring of blood glucose*, Diabetes Care (1987)
- Marling & Bunescu, *The OhioT1DM Dataset for Blood Glucose Level Prediction* (2020)
