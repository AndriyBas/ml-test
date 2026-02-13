# Dispute Prediction API — Vercel Deployment Guide

## Overview

This project deploys a **dispute prediction ML model** as a Vercel Serverless Function.
The model is an XGBoost classifier trained on support-interaction data, exported to ONNX
format, and served via `onnxruntime-node`.

**Model**: XGBoost (V3, tuned) — 36 features, binary classification
**Performance**: ROC-AUC 0.8375 | PR-AUC 0.3906 | F1 0.4280 (at optimal threshold)

---

## Project Structure

```
vercel-dispute-model/
├── api/
│   └── predict-dispute.ts    # Serverless function (API endpoint)
├── model/
│   └── model_v3.onnx         # ONNX model file (433 KB)
├── package.json
├── tsconfig.json
├── vercel.json                # Vercel config (bundles model/ into function)
└── DEPLOYMENT.md              # This file
```

---

## Quick Start

### 1. Install dependencies

```bash
cd vercel-dispute-model
npm install
```

### 2. Test locally

```bash
npx vercel dev
```

### 3. Deploy to Vercel

```bash
npx vercel --prod
```

---

## API Reference

### `POST /api/predict-dispute`

Predicts whether a user will open a payment dispute.

#### Single Prediction

**Request:**

```bash
curl -X POST https://your-project.vercel.app/api/predict-dispute \
  -H "Content-Type: application/json" \
  -d '{
    "ampDevice": "iOS",
    "ampDeviceType": "Apple iPhone",
    "ampLanguage": "English",
    "ampOs": "Mobile Safari",
    "ampTimeOnSiteMins": 3.3,
    "ampTotalEvents": 21,
    "ampTotalSessions": 1,
    "ampUserActionEvents": 1,
    "cardBinCountryCode": "CA",
    "cardBrand": "VISA",
    "cardType": "DEBIT",
    "config_type": "convert",
    "country": "CA",
    "feedback_rating": null,
    "gender": "female",
    "initialFormId": "jpg-to-png",
    "isAuthorized": 0,
    "isRefundEmailSent": 0,
    "lastFullPaidCycleAttempt": 0,
    "localDayOfWeekOfFirstFullPayment": null,
    "localDayOfWeekOfTrailPayment": "Tuesday",
    "localHourOfFirstFullPayment": null,
    "localHourOfTrialPayment": 7,
    "numberOfFullPaidCharges": 0,
    "paymentSource": "PayPalCard",
    "selectedTrialPrice": 1.99,
    "supportRequestType": "other",
    "supportAverageHoursBetweenMessageDays": null,
    "supportAverageMessageSeverity": 1,
    "supportAverageMinutesBetweenMessages": null,
    "supportHoursToMessageAfterLastPayment": null,
    "supportLang": "en",
    "supportLastMessageSeverity": 1,
    "supportMedianMessageSeverity": 1,
    "supportNumberOfMessages": 1,
    "supportNumberOfRefundMessages": 0
  }'
```

**Response:**

```json
{
  "prediction": {
    "disputeProbability": 0.4982,
    "noDisputeProbability": 0.5018,
    "predictedDispute": false,
    "threshold": 0.7279
  }
}
```

#### Batch Prediction (up to 100)

**Request** — send an array:

```bash
curl -X POST https://your-project.vercel.app/api/predict-dispute \
  -H "Content-Type: application/json" \
  -d '[
    { "ampDevice": "iOS", "ampDeviceType": "Apple iPhone", ... },
    { "ampDevice": "Windows", "ampDeviceType": "Windows", ... }
  ]'
```

**Response:**

```json
{
  "predictions": [
    { "disputeProbability": 0.4982, "noDisputeProbability": 0.5018, "predictedDispute": false, "threshold": 0.7279 },
    { "disputeProbability": 0.8123, "noDisputeProbability": 0.1877, "predictedDispute": true, "threshold": 0.7279 }
  ]
}
```

---

## Input Parameters (36 features)

### Categorical Features (16) — pass as strings

| # | Parameter | Type | Example Values |
|---|-----------|------|----------------|
| 1 | `ampDevice` | string | `"iOS"`, `"Android"`, `"Windows"`, `"Mac OS X"`, `"Linux"`, `"Chrome OS"`, `"Ubuntu"` |
| 2 | `ampDeviceType` | string | `"Apple iPhone"`, `"Apple iPad"`, `"Android"`, `"Windows"`, `"Mac"`, `"Linux"`, `"Ubuntu"` |
| 3 | `ampLanguage` | string | `"English"`, `"French"`, `"German"`, `"Spanish"`, `"Portuguese"`, `"Italian"`, `"Dutch"`, `"Polish"`, `"Russian"`, `"Arabic"`, `"Chinese"`, `"Korean"`, `"Turkish"`, etc. |
| 4 | `ampOs` | string | `"Mobile Safari"`, `"Chrome"`, `"Chrome Mobile"`, `"Safari"`, `"Firefox"`, `"Edge"`, `"Samsung Internet"`, `"Opera"`, etc. |
| 5 | `cardBinCountryCode` | string | ISO 2-letter: `"US"`, `"GB"`, `"CA"`, `"DE"`, `"FR"`, `"AU"`, etc. |
| 6 | `cardBrand` | string | `"VISA"`, `"MASTERCARD"`, `"AMEX"`, `"DISCOVER"` |
| 7 | `cardType` | string | `"CREDIT"`, `"DEBIT"` |
| 8 | `config_type` | string | `"convert"`, `"edit"`, `"translate"` |
| 9 | `country` | string | ISO 2-letter: `"US"`, `"GB"`, `"CA"`, `"DE"`, `"FR"`, etc. |
| 10 | `gender` | string | `"male"`, `"female"` |
| 11 | `initialFormId` | string | e.g. `"compress-pdf"`, `"merge-pdf"`, `"jpg-to-png"`, `"translate-pdf"`, `"edit-pdf"`, etc. (106 known values) |
| 12 | `localDayOfWeekOfFirstFullPayment` | string | `"Monday"` through `"Sunday"` |
| 13 | `localDayOfWeekOfTrailPayment` | string | `"Monday"` through `"Sunday"` |
| 14 | `paymentSource` | string | `"PayPal"`, `"PayPalApplePay"`, `"PayPalCard"` |
| 15 | `supportRequestType` | string | `"cancel"`, `"refund"`, `"refund-repeat"`, `"other"` |
| 16 | `supportLang` | string | `"en"`, `"de"`, `"es"`, `"fr"`, `"it"`, `"pt"`, `"ru"`, `"uk"`, `"zh"`, etc. |

### Numeric Features (20) — pass as numbers

| # | Parameter | Type | Description |
|---|-----------|------|-------------|
| 1 | `ampTimeOnSiteMins` | number | Total time on site in minutes |
| 2 | `ampTotalEvents` | number | Total analytics events |
| 3 | `ampTotalSessions` | number | Total sessions |
| 4 | `ampUserActionEvents` | number | User action events count |
| 5 | `isAuthorized` | number | 0 or 1 — whether payment was authorized |
| 6 | `isRefundEmailSent` | number | 0 or 1 — whether refund email was sent |
| 7 | `lastFullPaidCycleAttempt` | number | Last full paid cycle attempt number |
| 8 | `localHourOfFirstFullPayment` | number | Hour (0–23) of first full payment |
| 9 | `localHourOfTrialPayment` | number | Hour (0–23) of trial payment |
| 10 | `numberOfFullPaidCharges` | number | Count of full paid charges |
| 11 | `selectedTrialPrice` | number | Trial price (e.g. 0.99, 1.99) |
| 12 | `feedback_rating` | number | Feedback rating value |
| 13 | `supportAverageHoursBetweenMessageDays` | number | Avg hours between support message days |
| 14 | `supportAverageMessageSeverity` | number | Average severity of support messages |
| 15 | `supportAverageMinutesBetweenMessages` | number | Avg minutes between support messages |
| 16 | `supportHoursToMessageAfterLastPayment` | number | Hours from last payment to support message |
| 17 | `supportLastMessageSeverity` | number | Severity of most recent support message |
| 18 | `supportMedianMessageSeverity` | number | Median severity of support messages |
| 19 | `supportNumberOfMessages` | number | Total support messages |
| 20 | `supportNumberOfRefundMessages` | number | Number of refund-related support messages |

### Handling Missing Values

- **Numeric**: pass `null`, `undefined`, or omit the field → treated as `-1`
- **Categorical**: pass `null`, `undefined`, `""`, or omit → treated as `"MISSING"`
- **Unknown categorical values** (not seen during training): also mapped to `"MISSING"`

---

## Understanding the Response

| Field | Type | Description |
|-------|------|-------------|
| `disputeProbability` | number (0–1) | Probability the user will open a dispute |
| `noDisputeProbability` | number (0–1) | Probability the user will NOT open a dispute |
| `predictedDispute` | boolean | `true` if `disputeProbability >= threshold` |
| `threshold` | number | The optimal threshold (0.7279) used for the binary decision |

### Interpreting `disputeProbability`

| Range | Risk Level | Suggested Action |
|-------|-----------|-----------------|
| 0.00 – 0.30 | Low | Normal processing |
| 0.30 – 0.50 | Moderate | Monitor user activity |
| 0.50 – 0.73 | High | Consider proactive support outreach |
| 0.73 – 1.00 | Very High (`predictedDispute: true`) | Immediate intervention recommended |

> The optimal threshold of **0.7279** was chosen to maximize F1 score (balancing
> precision and recall). You can use a lower threshold (e.g. 0.5) for higher
> recall at the cost of more false positives, or use the raw probability for
> your own risk scoring.

---

## Vercel Configuration Notes

### `vercel.json` settings

- **`includeFiles: "model/**"`** — ensures the ONNX file is bundled with the function
- **`memory: 512`** — 512 MB RAM is sufficient for this model (~433 KB ONNX)
- **`maxDuration: 10`** — 10s timeout; typical inference is <100ms after cold start

### Cold Start

The first invocation loads the ONNX model into memory (~1-2s). Subsequent
requests reuse the cached session and are very fast (<50ms). Vercel keeps
the function warm for several minutes between requests.

### Model Size Limits

The ONNX model is only 433 KB, well within Vercel's 50 MB function size limit.

---

## Integration Examples

### JavaScript / TypeScript (Node.js)

```typescript
async function predictDispute(userData: Record<string, any>) {
  const response = await fetch("https://your-project.vercel.app/api/predict-dispute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(userData),
  });
  const result = await response.json();
  return result.prediction;
}

// Usage
const prediction = await predictDispute({
  ampDevice: "iOS",
  ampDeviceType: "Apple iPhone",
  ampLanguage: "English",
  ampOs: "Mobile Safari",
  ampTimeOnSiteMins: 5.5,
  ampTotalEvents: 27,
  ampTotalSessions: 1,
  ampUserActionEvents: 1,
  cardBrand: "MASTERCARD",
  cardType: "CREDIT",
  config_type: "translate",
  country: "GB",
  feedback_rating: 1,
  gender: "male",
  initialFormId: "translate-image",
  isAuthorized: 0,
  isRefundEmailSent: 0,
  lastFullPaidCycleAttempt: 0,
  localDayOfWeekOfTrailPayment: "Tuesday",
  localHourOfTrialPayment: 11,
  numberOfFullPaidCharges: 0,
  paymentSource: "PayPalApplePay",
  selectedTrialPrice: 0.99,
  supportRequestType: "other",
  supportAverageMessageSeverity: 1,
  supportLang: "en",
  supportLastMessageSeverity: 1,
  supportMedianMessageSeverity: 1,
  supportNumberOfMessages: 1,
  supportNumberOfRefundMessages: 0,
});

console.log(prediction);
// { disputeProbability: 0.xxxx, predictedDispute: false, ... }
```

### Python

```python
import requests

resp = requests.post(
    "https://your-project.vercel.app/api/predict-dispute",
    json={
        "ampDevice": "iOS",
        "ampDeviceType": "Apple iPhone",
        "ampLanguage": "English",
        "ampOs": "Mobile Safari",
        # ... all 36 features ...
    },
)
print(resp.json())
```

### Batch prediction (Python)

```python
users = [
    {"ampDevice": "iOS", "country": "US", ...},
    {"ampDevice": "Android", "country": "DE", ...},
]
resp = requests.post(
    "https://your-project.vercel.app/api/predict-dispute",
    json=users,
)
for pred in resp.json()["predictions"]:
    print(f"Dispute prob: {pred['disputeProbability']:.2%}")
```

---

## Minimal Payload Example

You can send only the features you have — everything else defaults to "MISSING" / -1:

```bash
curl -X POST https://your-project.vercel.app/api/predict-dispute \
  -H "Content-Type: application/json" \
  -d '{
    "country": "US",
    "paymentSource": "PayPalCard",
    "cardType": "DEBIT",
    "supportRequestType": "refund",
    "supportNumberOfMessages": 3,
    "supportAverageMessageSeverity": 4,
    "supportLastMessageSeverity": 5
  }'
```

This works, but predictions are more accurate when all 36 features are provided.

---

## Updating the Model

1. Re-train using `train_model_support_v3.py` (or a new version)
2. Run `export_model_v3.py` to generate a new `.onnx` file
3. Copy the new `.onnx` file to `vercel-dispute-model/model/`
4. If label encoders changed (new categories), update the `LABEL_ENCODERS` in `api/predict-dispute.ts`
5. Redeploy: `npx vercel --prod`
