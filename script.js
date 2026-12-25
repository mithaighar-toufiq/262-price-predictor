'use strict';

/* Embedded synthetic sample dataset: 48 invented house sales generated from
   a fixed formula plus noise, with a seeded random generator so every visit
   sees exactly the same data. Prices are in INR. */
var FEATURES = [
  { key: 'area', label: 'Built-up area (per sq ft)', unit: 'sq ft' },
  { key: 'bedrooms', label: 'Bedrooms (per room)', unit: 'rooms' },
  { key: 'bathrooms', label: 'Bathrooms (per room)', unit: 'rooms' },
  { key: 'age', label: 'Age (per year)', unit: 'years' },
  { key: 'distance', label: 'Distance to centre (per km)', unit: 'km' }
];
var LIMITS = {
  area: { min: 200, max: 10000, label: 'Built-up area', integer: false },
  bedrooms: { min: 1, max: 10, label: 'Bedrooms', integer: true },
  bathrooms: { min: 1, max: 8, label: 'Bathrooms', integer: true },
  age: { min: 0, max: 80, label: 'Age of house', integer: true },
  distance: { min: 0, max: 60, label: 'Distance to city centre', integer: false }
};
var STORE_KEY = 'tousi262-inputs';
var SAMPLE_HOUSES = [
  { area: 750, bedrooms: 2, bathrooms: 1, age: 12, distance: 9 },
  { area: 1650, bedrooms: 4, bathrooms: 3, age: 2, distance: 2.5 },
  { area: 980, bedrooms: 3, bathrooms: 2, age: 20, distance: 14 },
  { area: 2200, bedrooms: 5, bathrooms: 4, age: 0, distance: 1 }
];

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function generateData() {
  var rand = mulberry32(20261213);
  var rows = [];
  for (var i = 0; i < 48; i++) {
    var area = Math.round((550 + rand() * 1850) / 10) * 10;
    var bedrooms = 1 + Math.floor(rand() * 5);
    var bathrooms = 1 + Math.floor(rand() * 4);
    var age = Math.floor(rand() * 31);
    var distance = Math.round(rand() * 36) / 2;
    var base = 1400000 + 4300 * area + 320000 * bedrooms + 240000 * bathrooms
      - 45000 * age - 120000 * distance;
    var price = Math.round(base * (0.92 + rand() * 0.16) / 1000) * 1000;
    rows.push({
      area: area, bedrooms: bedrooms, bathrooms: bathrooms, age: age,
      distance: distance, price: Math.max(price, 300000),
      test: i % 4 === 3
    });
  }
  return rows;
}

var DATA = generateData();

function featuresOf(row) {
  return FEATURES.map(function (f) { return Number(row[f.key]); });
}

/* Solve A x = b by Gaussian elimination with partial pivoting. */
function solveLinear(A, b) {
  var n = b.length;
  var M = A.map(function (row, i) { return row.concat([b[i]]); });
  for (var col = 0; col < n; col++) {
    var pivot = col;
    for (var r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) throw new Error('Singular matrix: cannot train on this data.');
    var tmp = M[col]; M[col] = M[pivot]; M[pivot] = tmp;
    for (var r2 = col + 1; r2 < n; r2++) {
      var factor = M[r2][col] / M[col][col];
      for (var c = col; c <= n; c++) M[r2][c] -= factor * M[col][c];
    }
  }
  var x = new Array(n).fill(0);
  for (var i = n - 1; i >= 0; i--) {
    var sum = M[i][n];
    for (var j = i + 1; j < n; j++) sum -= M[i][j] * x[j];
    x[i] = sum / M[i][i];
  }
  return x;
}

/* Linear regression via the normal equations on standardised features,
   then converted back to original units (INR per sq ft, per room, ...). */
function trainModel(rows) {
  var train = rows.filter(function (r) { return !r.test; });
  var test = rows.filter(function (r) { return r.test; });
  var d = FEATURES.length;
  var means = [], stds = [];
  for (var j = 0; j < d; j++) {
    var vals = train.map(function (r) { return featuresOf(r)[j]; });
    var mean = vals.reduce(function (s, v) { return s + v; }, 0) / vals.length;
    var variance = vals.reduce(function (s, v) { return s + (v - mean) * (v - mean); }, 0) / vals.length;
    means.push(mean);
    stds.push(Math.sqrt(variance) || 1);
  }
  var size = d + 1;
  var XtX = [], XtY = new Array(size).fill(0);
  for (var a = 0; a < size; a++) XtX.push(new Array(size).fill(0));
  train.forEach(function (row) {
    var x = [1].concat(featuresOf(row).map(function (v, j2) { return (v - means[j2]) / stds[j2]; }));
    for (var p = 0; p < size; p++) {
      XtY[p] += x[p] * row.price;
      for (var q = 0; q < size; q++) XtX[p][q] += x[p] * x[q];
    }
  });
  var w = solveLinear(XtX, XtY);
  var coefficients = [];
  var intercept = w[0];
  for (var k = 0; k < d; k++) {
    coefficients.push(w[k + 1] / stds[k]);
    intercept -= w[k + 1] * means[k] / stds[k];
  }
  return {
    intercept: intercept, coefficients: coefficients,
    trainCount: train.length, testCount: test.length
  };
}

function predict(model, features) {
  var total = model.intercept;
  for (var i = 0; i < features.length; i++) total += model.coefficients[i] * features[i];
  return total;
}

function metrics(model, rows) {
  var n = rows.length;
  var meanY = rows.reduce(function (s, r) { return s + r.price; }, 0) / n;
  var ssRes = 0, ssTot = 0, absErr = 0, pctErr = 0;
  rows.forEach(function (r) {
    var p = predict(model, featuresOf(r));
    ssRes += (r.price - p) * (r.price - p);
    ssTot += (r.price - meanY) * (r.price - meanY);
    absErr += Math.abs(r.price - p);
    pctErr += Math.abs(r.price - p) / r.price;
  });
  return {
    count: n,
    r2: ssTot === 0 ? 0 : 1 - ssRes / ssTot,
    mae: absErr / n,
    rmse: Math.sqrt(ssRes / n),
    mape: (pctErr / n) * 100
  };
}

var MODEL = trainModel(DATA);
var TEST_METRICS = metrics(MODEL, DATA.filter(function (r) { return r.test; }));
var TRAIN_METRICS = metrics(MODEL, DATA.filter(function (r) { return !r.test; }));

function esc(s) {
  return String(s).replace(/[&<>"']/g, function (c) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
  });
}
function formatINR(n) {
  return 'INR ' + Math.round(n).toLocaleString('en-IN');
}
function friendlyINR(n) {
  var abs = Math.abs(n);
  if (abs >= 10000000) return 'about INR ' + (n / 10000000).toFixed(2) + ' crore';
  if (abs >= 100000) return 'about INR ' + (n / 100000).toFixed(1) + ' lakh';
  return formatINR(n);
}
function signedINR(n) {
  return (n >= 0 ? '+ ' : '- ') + formatINR(Math.abs(n)).replace('INR ', 'INR ');
}

function validate(values) {
  for (var i = 0; i < FEATURES.length; i++) {
    var key = FEATURES[i].key;
    var lim = LIMITS[key];
    var v = values[key];
    if (v === '' || v === null || v === undefined || !isFinite(Number(v))) {
      return lim.label + ' must be a number.';
    }
    v = Number(v);
    if (lim.integer && Math.round(v) !== v) return lim.label + ' must be a whole number.';
    if (v < lim.min || v > lim.max) {
      return lim.label + ' must be between ' + lim.min + ' and ' + lim.max + '.';
    }
  }
  return null;
}

function saveInputs(values) {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(values)); } catch (e) { /* storage unavailable: continue without saving */ }
}
function loadInputs() {
  try {
    var raw = localStorage.getItem(STORE_KEY);
    if (!raw) return null;
    var data = JSON.parse(raw);
    return validate(data) === null ? data : null;
  } catch (e) { return null; }
}

function renderReport() {
  document.getElementById('trainInfo').textContent =
    'Trained by normal equations on ' + MODEL.trainCount + ' sample sales, measured on ' +
    MODEL.testCount + ' held-out test sales the model never saw. Metrics below are computed live from the embedded data.';
  var cards = [
    { v: TEST_METRICS.r2.toFixed(3), k: 'R2 on held-out test houses (1.0 is perfect)' },
    { v: 'INR ' + (TEST_METRICS.mae / 100000).toFixed(1) + ' lakh', k: 'Mean absolute error on test houses' },
    { v: TEST_METRICS.mape.toFixed(1) + '%', k: 'Mean absolute percentage error on test houses' },
    { v: TRAIN_METRICS.r2.toFixed(3), k: 'R2 on training houses (in-sample, optimistic)' }
  ];
  document.getElementById('metrics').innerHTML = cards.map(function (c) {
    return '<div class="metric"><div class="v">' + esc(c.v) + '</div><div class="k">' + esc(c.k) + '</div></div>';
  }).join('');

  var rows = FEATURES.map(function (f, i) {
    var c = MODEL.coefficients[i];
    return '<tr><td>' + esc(f.label) + '</td><td class="' + (c >= 0 ? 'pos' : 'neg') + '">' +
      signedINR(c) + '</td><td>' + (c >= 0 ? 'raises price' : 'lowers price') + '</td></tr>';
  }).join('');
  document.getElementById('coefTable').innerHTML =
    '<tr><th>Feature</th><th>Coefficient</th><th>Effect</th></tr>' + rows;

  document.getElementById('equation').textContent =
    'price = ' + formatINR(MODEL.intercept) + FEATURES.map(function (f, i) {
      var c = MODEL.coefficients[i];
      return ' ' + (c >= 0 ? '+' : '-') + ' ' + Math.abs(Math.round(c)).toLocaleString('en-IN') + ' x ' + f.key;
    }).join('');
}

function renderChart() {
  var test = DATA.filter(function (r) { return r.test; });
  var points = test.map(function (r) {
    return { actual: r.price / 100000, predicted: predict(MODEL, featuresOf(r)) / 100000 };
  });
  var all = [];
  points.forEach(function (p) { all.push(p.actual, p.predicted); });
  var lo = Math.floor(Math.min.apply(null, all) / 10) * 10;
  var hi = Math.ceil(Math.max.apply(null, all) / 10) * 10;
  if (hi - lo < 20) hi = lo + 20;
  var W = 720, H = 440, ml = 70, mr = 20, mt = 20, mb = 55;
  var plotW = W - ml - mr, plotH = H - mt - mb;
  function X(v) { return ml + ((v - lo) / (hi - lo)) * plotW; }
  function Y(v) { return mt + plotH - ((v - lo) / (hi - lo)) * plotH; }
  var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Scatter chart of actual versus predicted house prices in lakh INR">';
  var ticks = 5;
  for (var i = 0; i <= ticks; i++) {
    var v = lo + ((hi - lo) * i) / ticks;
    svg += '<line x1="' + X(v) + '" y1="' + mt + '" x2="' + X(v) + '" y2="' + (mt + plotH) + '" stroke="#e3e7d8"/>' +
      '<line x1="' + ml + '" y1="' + Y(v) + '" x2="' + (ml + plotW) + '" y2="' + Y(v) + '" stroke="#e3e7d8"/>' +
      '<text x="' + X(v) + '" y="' + (mt + plotH + 20) + '" font-size="12" text-anchor="middle" fill="#55614f">' + Math.round(v) + '</text>' +
      '<text x="' + (ml - 8) + '" y="' + (Y(v) + 4) + '" font-size="12" text-anchor="end" fill="#55614f">' + Math.round(v) + '</text>';
  }
  svg += '<line x1="' + X(lo) + '" y1="' + Y(lo) + '" x2="' + X(hi) + '" y2="' + Y(hi) +
    '" stroke="#a63d2f" stroke-width="2" stroke-dasharray="7 5"/>' +
    '<text x="' + (ml + plotW - 6) + '" y="' + (mt + 16) + '" font-size="12" text-anchor="end" fill="#a63d2f">perfect prediction line</text>';
  points.forEach(function (p) {
    svg += '<circle cx="' + X(p.actual) + '" cy="' + Y(p.predicted) + '" r="6" fill="#256b47" fill-opacity="0.75" stroke="#173f2c">' +
      '<title>Actual INR ' + p.actual.toFixed(1) + ' lakh, predicted INR ' + p.predicted.toFixed(1) + ' lakh</title></circle>';
  });
  svg += '<text x="' + (ml + plotW / 2) + '" y="' + (H - 8) + '" font-size="13" text-anchor="middle" fill="#1d2a22">Actual price (INR lakh)</text>' +
    '<text x="18" y="' + (mt + plotH / 2) + '" font-size="13" text-anchor="middle" fill="#1d2a22" transform="rotate(-90 18 ' + (mt + plotH / 2) + ')">Predicted price (INR lakh)</text>' +
    '</svg>';
  document.getElementById('chart').innerHTML = svg;
}

function renderData() {
  var head = '<tr><th>#</th><th>Area (sq ft)</th><th>Bed</th><th>Bath</th><th>Age (yrs)</th><th>Distance (km)</th><th>Price</th><th>Used for</th></tr>';
  var rows = DATA.map(function (r, i) {
    return '<tr><td>' + (i + 1) + '</td><td>' + r.area + '</td><td>' + r.bedrooms + '</td><td>' +
      r.bathrooms + '</td><td>' + r.age + '</td><td>' + r.distance + '</td><td>' + formatINR(r.price) +
      '</td><td>' + (r.test ? 'test' : 'training') + '</td></tr>';
  }).join('');
  document.getElementById('dataTable').innerHTML = head + rows;
}

function readForm() {
  var values = {};
  FEATURES.forEach(function (f) {
    values[f.key] = document.getElementById(f.key).value;
  });
  return values;
}
function fillForm(values) {
  FEATURES.forEach(function (f) {
    document.getElementById(f.key).value = values[f.key];
  });
}

function showPrediction(values) {
  var error = validate(values);
  var errorEl = document.getElementById('formError');
  var resultEl = document.getElementById('result');
  if (error) {
    errorEl.textContent = error;
    resultEl.innerHTML = '';
    return null;
  }
  errorEl.textContent = '';
  var numeric = {};
  FEATURES.forEach(function (f) { numeric[f.key] = Number(values[f.key]); });
  var price = predict(MODEL, featuresOf(numeric));
  saveInputs(numeric);
  var low = Math.max(price - TEST_METRICS.mae, 0);
  var high = price + TEST_METRICS.mae;
  var warning = price < 300000
    ? '<div class="band">Warning: this is below the sample data range, so the straight-line model is extrapolating and the number is unreliable.</div>'
    : '';
  resultEl.innerHTML = '<div class="card"><div class="label">Predicted price</div>' +
    '<div class="price">' + formatINR(Math.max(price, 0)) + '</div>' +
    '<div class="friendly">' + esc(friendlyINR(Math.max(price, 0))) + '</div>' +
    '<div class="band">Typical error band from held-out test houses: ' + formatINR(low) +
    ' to ' + formatINR(high) + ' (plus/minus the mean absolute error of INR ' +
    (TEST_METRICS.mae / 100000).toFixed(1) + ' lakh).</div>' + warning + '</div>';
  return price;
}

var sampleIndex = 0;
function init() {
  renderReport();
  renderChart();
  renderData();
  var saved = loadInputs();
  if (saved) fillForm(saved);
  showPrediction(readForm());
  document.getElementById('predictForm').addEventListener('submit', function (ev) {
    ev.preventDefault();
    showPrediction(readForm());
  });
  document.getElementById('sampleBtn').addEventListener('click', function () {
    var sample = SAMPLE_HOUSES[sampleIndex % SAMPLE_HOUSES.length];
    sampleIndex++;
    fillForm(sample);
    showPrediction(sample);
  });
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
}

/* Exposed for the automated double-check tests. */
window.PricePredictor = {
  DATA: DATA, MODEL: MODEL, FEATURES: FEATURES,
  generateData: generateData, trainModel: trainModel, predict: predict,
  metrics: metrics, validate: validate, formatINR: formatINR,
  testMetrics: TEST_METRICS, trainMetrics: TRAIN_METRICS
};
