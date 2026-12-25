# 262 Price Predictor

Level: AI

Built by MITHAIGHAR TOUFIQ

## What it is

A linear regression model trained live in the browser on an embedded sample
dataset of 48 synthetic house sales. Enter area, bedrooms, bathrooms, age
and distance to the city centre, and it predicts a price in INR with an
error band taken from held-out test houses.

Honest label: local classical machine learning only. Not a cloud LLM, not
deep learning, and not a valuation of any real property. The sales data is
invented sample data generated from a fixed formula plus noise with a seeded
random generator, so every visit sees the same dataset. The full dataset is
visible on the page.

## How it works

- Features are standardised, then the model is solved exactly with the
  normal equations (Gaussian elimination with partial pivoting) - no
  iterative approximation and no external library.
- Coefficients are converted back to original units and shown as INR per
  sq ft, per bedroom, per bathroom, per year of age and per km of distance,
  along with the full prediction equation.
- 36 sales train the model; 12 held-out sales measure it. R2, mean absolute
  error and mean absolute percentage error are computed live on the test
  houses, and the training R2 is shown separately and labelled optimistic.
- An SVG scatter chart plots actual vs predicted prices for the test houses
  against the perfect-prediction line.
- Inputs are validated against sensible ranges with plain error messages.
  The last valid inputs are kept in guarded localStorage (try/catch, safe
  from file:// and private mode).
- Predictions below the sample data range carry an extrapolation warning
  instead of a confident-looking number.

## Files

- `index.html` - page structure
- `style.css` - styling, responsive, no external fonts or assets
- `script.js` - dataset, regression training, metrics and chart; no network
- `README.md` - this file

Open `index.html` directly in a browser (file:// works, fully offline).

## Honest limits

- The data is synthetic and generated from a linear formula, so the model
  looks better here than it would on real property markets, where location,
  floor, facing, legal status and market timing matter and relationships
  are not straight lines.
- Linear regression assumes each feature adds a fixed INR amount regardless
  of the others; real prices do not behave that way at the extremes.
- 48 rows and 5 features is a teaching-size dataset. Nothing here should be
  used to price, buy or sell a real house.
