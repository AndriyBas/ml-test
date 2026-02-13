/**
 * Vercel Serverless Function — Dispute Prediction API
 * =====================================================
 * Runs the V3 XGBoost model (exported as ONNX) via onnxruntime-node.
 *
 * POST /api/predict-dispute
 *
 * Accepts raw feature values (strings / numbers), applies the same
 * preprocessing that was used during training (label encoding for
 * categoricals, -1 sentinel for missing numerics), runs inference,
 * and returns the dispute probability + prediction.
 */

import type { VercelRequest, VercelResponse } from "@vercel/node";
import * as ort from "onnxruntime-node";
import path from "path";
import fs from "fs";

// ─── Model metadata (embedded at build time from model_v3_metadata.json) ───
// In production you'd import this from a shared file; here it's inlined
// for a fully self-contained example.

const OPTIMAL_THRESHOLD = 0.7279;

/** Ordered feature names — the ONNX model expects values in this exact order */
const FEATURE_NAMES: string[] = [
  "ampDevice",
  "ampDeviceType",
  "ampLanguage",
  "ampOs",
  "ampTimeOnSiteMins",
  "ampTotalEvents",
  "ampTotalSessions",
  "ampUserActionEvents",
  "cardBinCountryCode",
  "cardBrand",
  "cardType",
  "config_type",
  "country",
  "feedback_rating",
  "gender",
  "initialFormId",
  "isAuthorized",
  "isRefundEmailSent",
  "lastFullPaidCycleAttempt",
  "localDayOfWeekOfFirstFullPayment",
  "localDayOfWeekOfTrailPayment",
  "localHourOfFirstFullPayment",
  "localHourOfTrialPayment",
  "numberOfFullPaidCharges",
  "paymentSource",
  "selectedTrialPrice",
  "supportRequestType",
  "supportAverageHoursBetweenMessageDays",
  "supportAverageMessageSeverity",
  "supportAverageMinutesBetweenMessages",
  "supportHoursToMessageAfterLastPayment",
  "supportLang",
  "supportLastMessageSeverity",
  "supportMedianMessageSeverity",
  "supportNumberOfMessages",
  "supportNumberOfRefundMessages",
];

const NUMERIC_FEATURES = new Set([
  "ampTimeOnSiteMins",
  "ampTotalEvents",
  "ampTotalSessions",
  "ampUserActionEvents",
  "isAuthorized",
  "isRefundEmailSent",
  "lastFullPaidCycleAttempt",
  "localHourOfFirstFullPayment",
  "localHourOfTrialPayment",
  "numberOfFullPaidCharges",
  "selectedTrialPrice",
  "feedback_rating",
  "supportAverageHoursBetweenMessageDays",
  "supportAverageMessageSeverity",
  "supportAverageMinutesBetweenMessages",
  "supportHoursToMessageAfterLastPayment",
  "supportLastMessageSeverity",
  "supportMedianMessageSeverity",
  "supportNumberOfMessages",
  "supportNumberOfRefundMessages",
]);

/**
 * Label encoder mappings — maps raw string values → integer codes.
 * Generated from the training pipeline. For any unseen value,
 * we fall back to the "MISSING" code.
 */
const LABEL_ENCODERS: Record<string, Record<string, number>> = {
  ampDevice: { Android: 0, "Chrome OS": 1, Linux: 2, MISSING: 3, "Mac OS X": 4, Ubuntu: 5, Windows: 6, iOS: 7 },
  ampDeviceType: { Android: 0, "Apple iPad": 1, "Apple iPhone": 2, Linux: 3, MISSING: 4, Mac: 5, Ubuntu: 6, Windows: 7 },
  ampLanguage: { Arabic: 0, Bulgarian: 1, Catalan: 2, Chinese: 3, Croatian: 4, Czech: 5, Dutch: 6, English: 7, Finnish: 8, French: 9, Georgian: 10, German: 11, Greek: 12, Hebrew: 13, Hungarian: 14, Italian: 15, Korean: 16, Luxembourgish: 17, MISSING: 18, Norwegian: 19, Polish: 20, Portuguese: 21, Romanian: 22, Russian: 23, Serbian: 24, Slovak: 25, Slovenian: 26, Spanish: 27, Thai: 28, Turkish: 29, Ukrainian: 30, Vietnamese: 31 },
  ampOs: { "Amazon Silk": 0, Chrome: 1, "Chrome Mobile": 2, "Chrome Mobile WebView": 3, "Chrome Mobile iOS": 4, Edge: 5, "Edge Mobile": 6, Facebook: 7, Firefox: 8, "Firefox Mobile": 9, "Firefox iOS": 10, Google: 11, MISSING: 12, "Mobile Safari": 13, Opera: 14, "Opera Mobile": 15, Safari: 16, "Samsung Internet": 17, "Yandex Browser": 18 },
  cardBinCountryCode: { AE: 0, AG: 1, AT: 2, AU: 3, BD: 4, BE: 5, BG: 6, BM: 7, BR: 8, BS: 9, BW: 10, CA: 11, CD: 12, CH: 13, CN: 14, CY: 15, CZ: 16, DE: 17, FI: 18, FR: 19, GB: 20, GR: 21, HK: 22, HR: 23, ID: 24, IE: 25, IL: 26, IN: 27, IT: 28, KR: 29, KW: 30, KZ: 31, LK: 32, LT: 33, LU: 34, MA: 35, MISSING: 36, MN: 37, MT: 38, MX: 39, NG: 40, NI: 41, NL: 42, NO: 43, NZ: 44, OM: 45, PH: 46, PK: 47, PL: 48, PR: 49, RO: 50, SA: 51, SG: 52, SI: 53, TC: 54, TR: 55, UA: 56, US: 57, ZA: 58, ZW: 59 },
  cardBrand: { AMEX: 0, DISCOVER: 1, MASTERCARD: 2, MISSING: 3, VISA: 4 },
  cardType: { CREDIT: 0, DEBIT: 1, MISSING: 2 },
  config_type: { convert: 0, edit: 1, translate: 2 },
  country: { AE: 0, AL: 1, AM: 2, AR: 3, AT: 4, AU: 5, AW: 6, BD: 7, BE: 8, BG: 9, BH: 10, BN: 11, BR: 12, BS: 13, BW: 14, CA: 15, CH: 16, CL: 17, CM: 18, CN: 19, CO: 20, CR: 21, CY: 22, CZ: 23, DE: 24, DK: 25, DM: 26, DO: 27, DZ: 28, EC: 29, EE: 30, EG: 31, ES: 32, FI: 33, FR: 34, GB: 35, GE: 36, GH: 37, GP: 38, GR: 39, GT: 40, HK: 41, HR: 42, HU: 43, ID: 44, IE: 45, IL: 46, IN: 47, IT: 48, JO: 49, KE: 50, KH: 51, KR: 52, KW: 53, KZ: 54, LK: 55, LT: 56, LU: 57, LV: 58, MA: 59, MISSING: 60, MT: 61, MX: 62, MY: 63, NG: 64, NL: 65, NO: 66, NZ: 67, OM: 68, PE: 69, PF: 70, PH: 71, PK: 72, PL: 73, PR: 74, PT: 75, QA: 76, RO: 77, RS: 78, RU: 79, SA: 80, SE: 81, SG: 82, SK: 83, SO: 84, SR: 85, SX: 86, TC: 87, TR: 88, TW: 89, UA: 90, UG: 91, US: 92, VG: 93, VI: 94, VN: 95, ZA: 96, ZW: 97 },
  gender: { MISSING: 0, female: 1, male: 2 },
  initialFormId: { DoctorsNote: 0, FW9: 1, MISSING: 2, "annotate-pdf": 3, app_billing: 4, app_docs: 5, app_header: 6, app_home: 7, "avif-to-jpg": 8, "avif-to-png": 9, "azw3-to-pdf": 10, "compress-pdf": 11, "create-pdf": 12, "csv-to-excel": 13, "csv-to-pdf": 14, "delete-pdf-pages": 15, "docx-to-pdf": 16, "dwg-to-dxf": 17, "dwg-to-pdf": 18, "dxf-to-pdf": 19, "edit-pdf": 20, "english-to-french": 21, "english-to-spanish": 22, "eps-to-pdf": 23, "epub-to-mobi": 24, "epub-to-pdf": 25, "excel-to-pdf": 26, "extract-pdf-pages": 27, "fill-pdf": 28, "flatten-pdf": 29, "german-to-english": 30, "gif-to-jpg": 31, "gif-to-png": 32, "heic-to-jpg": 33, "heic-to-pdf": 34, "heic-to-png": 35, "html-to-pdf": 36, "image-to-pdf": 37, "image-to-text": 38, "image-to-word": 39, "italian-to-english": 40, "japanese-to-english": 41, "jpeg-to-jpg": 42, "jpg-to-excel": 43, "jpg-to-pdf": 44, "jpg-to-png": 45, "jpg-to-word": 46, "merge-pdf": 47, "mobi-to-pdf": 48, "ocr-pdf": 49, "organize-pdf": 50, "pages-to-pdf": 51, "password-protect-pdf": 52, "pdf-english-to-chinese-simplified": 53, "pdf-english-to-chinese-traditional": 54, "pdf-english-to-norwegian": 55, "pdf-english-to-romanian": 56, "pdf-hebrew-to-english": 57, "pdf-to-azw3": 58, "pdf-to-csv": 59, "pdf-to-docx": 60, "pdf-to-dxf": 61, "pdf-to-eps": 62, "pdf-to-epub": 63, "pdf-to-excel": 64, "pdf-to-html": 65, "pdf-to-image": 66, "pdf-to-jpg": 67, "pdf-to-mobi": 68, "pdf-to-picture": 69, "pdf-to-png": 70, "pdf-to-pptx": 71, "pdf-to-svg": 72, "pdf-to-text": 73, "pdf-to-tiff": 74, "pdf-to-word": 75, "pdf-ukrainian-to-english": 76, "picture-to-pdf": 77, "png-to-jpg": 78, "png-to-pdf": 79, "png-to-svg": 80, "png-to-webp": 81, "pptx-to-pdf": 82, "rotate-pdf": 83, "scanned-pdf-to-word": 84, "sign-pdf": 85, "spanish-to-english": 86, "split-pdf": 87, "svg-to-jpg": 88, "svg-to-pdf": 89, "svg-to-png": 90, "text-to-pdf": 91, "tiff-to-pdf": 92, "translate-docx": 93, "translate-excel": 94, "translate-image": 95, "translate-jpg": 96, "translate-pdf": 97, "translate-pptx": 98, "translate-word": 99, "unlock-pdf": 100, "webp-to-jpg": 101, "webp-to-pdf": 102, "webp-to-png": 103, "word-to-jpg": 104, "word-to-pdf": 105 },
  localDayOfWeekOfFirstFullPayment: { Friday: 0, MISSING: 1, Monday: 2, Saturday: 3, Sunday: 4, Thursday: 5, Tuesday: 6, Wednesday: 7 },
  localDayOfWeekOfTrailPayment: { Friday: 0, Monday: 1, Saturday: 2, Sunday: 3, Thursday: 4, Tuesday: 5, Wednesday: 6 },
  paymentSource: { PayPal: 0, PayPalApplePay: 1, PayPalCard: 2 },
  supportRequestType: { MISSING: 0, cancel: 1, other: 2, refund: 3, "refund-repeat": 4 },
  supportLang: { MISSING: 0, de: 1, en: 2, es: 3, fr: 4, it: 5, ko: 6, nl: 7, pl: 8, pt: 9, ro: 10, ru: 11, uk: 12, zh: 13 },
};

// ─── ONNX session (lazy singleton) ─────────────────────────────────────────

let sessionPromise: Promise<ort.InferenceSession> | null = null;

function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    // The .onnx file is bundled alongside the function via vercel.json config
    const modelPath = path.join(process.cwd(), "model", "model_v3.onnx");
    sessionPromise = ort.InferenceSession.create(modelPath, {
      executionProviders: ["cpu"],
    });
  }
  return sessionPromise;
}

// ─── Preprocessing ─────────────────────────────────────────────────────────

interface RawInput {
  [key: string]: string | number | null | undefined;
}

/**
 * Encode a single raw input object into a Float32Array[36]
 * following the exact same pipeline as the Python training code.
 */
function preprocessInput(raw: RawInput): Float32Array {
  const values = new Float32Array(FEATURE_NAMES.length);

  for (let i = 0; i < FEATURE_NAMES.length; i++) {
    const name = FEATURE_NAMES[i];
    const rawVal = raw[name];

    if (NUMERIC_FEATURES.has(name)) {
      // Numeric: parse to float, use -1 for missing
      if (rawVal === null || rawVal === undefined || rawVal === "") {
        values[i] = -1;
      } else {
        const num = typeof rawVal === "number" ? rawVal : parseFloat(String(rawVal));
        values[i] = isNaN(num) ? -1 : num;
      }
    } else {
      // Categorical: look up in label encoder, fall back to MISSING
      const encoder = LABEL_ENCODERS[name];
      if (!encoder) {
        values[i] = 0; // safety fallback
        continue;
      }
      const strVal = rawVal === null || rawVal === undefined || rawVal === ""
        ? "MISSING"
        : String(rawVal);
      values[i] = encoder[strVal] ?? encoder["MISSING"] ?? 0;
    }
  }

  return values;
}

// ─── Handler ───────────────────────────────────────────────────────────────

export default async function handler(req: VercelRequest, res: VercelResponse) {
  // Only accept POST
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST." });
  }

  try {
    const body = req.body;

    // Support both single prediction and batch
    const inputs: RawInput[] = Array.isArray(body) ? body : [body];

    if (inputs.length === 0) {
      return res.status(400).json({ error: "Request body must be a non-empty object or array." });
    }

    if (inputs.length > 100) {
      return res.status(400).json({ error: "Batch size limited to 100." });
    }

    // Load the ONNX model (cached after first call)
    const session = await getSession();

    // Preprocess all inputs
    const batchSize = inputs.length;
    const flatValues = new Float32Array(batchSize * FEATURE_NAMES.length);
    for (let b = 0; b < batchSize; b++) {
      const encoded = preprocessInput(inputs[b]);
      flatValues.set(encoded, b * FEATURE_NAMES.length);
    }

    // Create ONNX tensor
    const inputTensor = new ort.Tensor("float32", flatValues, [batchSize, FEATURE_NAMES.length]);

    // Run inference
    const results = await session.run({ features: inputTensor });

    // Extract probabilities — output "probabilities" has shape [batch, 2]
    const probData = results["probabilities"].data as Float32Array;

    // Build response
    const predictions = [];
    for (let b = 0; b < batchSize; b++) {
      const probNoDispute = probData[b * 2];
      const probDispute = probData[b * 2 + 1];
      const predictedDispute = probDispute >= OPTIMAL_THRESHOLD;

      predictions.push({
        disputeProbability: Math.round(probDispute * 10000) / 10000,
        noDisputeProbability: Math.round(probNoDispute * 10000) / 10000,
        predictedDispute,
        threshold: OPTIMAL_THRESHOLD,
      });
    }

    // Return single object if single input, array if batch
    const response = Array.isArray(body)
      ? { predictions }
      : { prediction: predictions[0] };

    return res.status(200).json(response);

  } catch (err: any) {
    console.error("Prediction error:", err);
    return res.status(500).json({ error: "Prediction failed", details: err.message });
  }
}
