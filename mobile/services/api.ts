import { Platform } from "react-native";
import Constants from "expo-constants";
import { fetch as expoFetch } from "expo/fetch";
import { File } from "expo-file-system";

import { getDeviceId } from "./device";
import type { PlateKind, ScanResponse, SelectedPhoto } from "../types/scan";

const CONFIGURED_API_URL = process.env.EXPO_PUBLIC_API_URL?.trim();
const API_URL = CONFIGURED_API_URL?.replace(/\/$/, "") ?? "";
const HEALTH_TIMEOUT_MS = 20_000;
const HEALTH_CACHE_MS = 30_000;
// Render free tier spins down after inactivity and can take 90+ seconds to wake.
// Give the backend a generous window so a cold start never looks like a failure.
const SCAN_TIMEOUT_MS = 120_000;

let healthVerifiedAt = 0;

async function checkBackendHealth(): Promise<void> {
  if (!API_URL) {
    throw new Error("EXPO_PUBLIC_API_URL is missing. Set it in mobile/.env and restart Expo with --clear.");
  }
  if (Date.now() - healthVerifiedAt < HEALTH_CACHE_MS) return;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
  try {
    const response = await expoFetch(`${API_URL}/health`, { signal: controller.signal });
    if (!response.ok) throw new Error(`Health check returned HTTP ${response.status}.`);
    healthVerifiedAt = Date.now();
  } catch (cause) {
    if (controller.signal.aborted) {
      throw new Error(`The app got no response from ${API_URL}/health within 5 seconds.`);
    }
    const detail = cause instanceof Error ? cause.message : String(cause);
    throw new Error(`The app could not verify the backend at ${API_URL}/health. ${detail}`);
  } finally {
    clearTimeout(timeout);
  }
}

export async function scanPlate(photo: SelectedPhoto): Promise<ScanResponse> {
  await checkBackendHealth();
  const image = new File(photo.uri);
  const form = new FormData();
  form.append("file", image, photo.fileName);

  const controller = new AbortController();
  let timeout: ReturnType<typeof setTimeout> | undefined;
  const timedOut = new Error(
    `The backend accepted the image but did not finish reading the plate within two minutes. ` +
      `This usually happens on the first request after the server has been idle (cold start). Try again.`,
  );
  const timeoutPromise = new Promise<never>((_, reject) => {
    timeout = setTimeout(() => {
      reject(timedOut);
      controller.abort();
    }, SCAN_TIMEOUT_MS);
  });
  try {
    let response: Response;
    try {
      response = await Promise.race([
        expoFetch(`${API_URL}/detect`, {
          method: "POST",
          body: form,
          signal: controller.signal,
        }),
        timeoutPromise,
      ]);
    } catch (cause) {
      if (cause === timedOut || controller.signal.aborted) throw timedOut;
      const detail = cause instanceof Error ? cause.message : String(cause);
      throw new Error(`Could not reach the backend at ${API_URL}/detect. ${detail}`);
    }

    const body = await Promise.race([response.json().catch(() => ({})), timeoutPromise]);
    if (!response.ok) {
      throw new Error((body as { detail?: string }).detail ?? `Scan failed (${response.status}).`);
    }
    return body as ScanResponse;
  } catch (cause) {
    if (cause === timedOut || controller.signal.aborted) throw timedOut;
    throw cause;
  } finally {
    if (timeout) clearTimeout(timeout);
  }
}

export type PlateFeedback = {
  correctedPlate: string;
  plateKind: PlateKind;
  detected: boolean;
  predictedPlate?: string | null;
  predictedRegion?: string | null;
  predictedModel?: string | null;
  boundingBox?: ScanResponse["bounding_box"];
  customCountry?: string;
  customPlateType?: string;
  teamKey?: string;
  source?: "scan" | "gallery" | "confirmation" | "correction";
  scanId?: string;
  detectorConfidence?: number | null;
  ocrConfidence?: number | null;
  scanMs?: number | null;
};

export type FeedbackReceipt = {
  feedback_id: string;
  status: string;
  duplicate_of?: string | null;
  split?: string | null;
  agreement_count?: number | null;
  reopened_auto_labels?: number | null;
};

function clientVersion(): string {
  return String(Constants.expoConfig?.version ?? "1.0.0");
}

export async function submitPlateFeedback(
  photo: SelectedPhoto,
  feedback: PlateFeedback,
): Promise<FeedbackReceipt> {
  await checkBackendHealth();
  const form = new FormData();
  form.append("file", new File(photo.uri), photo.fileName);
  form.append("corrected_plate", feedback.correctedPlate.trim());
  form.append("plate_kind", feedback.plateKind);
  form.append("detected", String(feedback.detected));
  form.append("predicted_plate", feedback.predictedPlate ?? "");
  form.append("predicted_region", feedback.predictedRegion ?? "");
  form.append("predicted_model", feedback.predictedModel ?? "");
  form.append("bounding_box", feedback.boundingBox ? JSON.stringify(feedback.boundingBox) : "");
  form.append("custom_country", feedback.customCountry ?? "");
  form.append("custom_plate_type", feedback.customPlateType ?? "");
  form.append("source", feedback.source ?? "scan");
  form.append("scan_id", feedback.scanId ?? "");
  form.append("scan_ms", feedback.scanMs != null ? String(Math.round(feedback.scanMs)) : "");
  form.append(
    "detector_confidence",
    feedback.detectorConfidence != null ? String(feedback.detectorConfidence) : "",
  );
  form.append("ocr_confidence", feedback.ocrConfidence != null ? String(feedback.ocrConfidence) : "");
  form.append("client_version", clientVersion());
  form.append("platform", Platform.OS);
  form.append("device_id", getDeviceId());

  const headers: Record<string, string> = {};
  if (feedback.teamKey?.trim()) headers["X-Feedback-Key"] = feedback.teamKey.trim();
  const response = await expoFetch(`${API_URL}/feedback`, { method: "POST", body: form, headers });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error((body as { detail?: string }).detail ?? `Feedback upload failed (${response.status}).`);
  }
  return body as FeedbackReceipt;
}

export async function wakeBackend(): Promise<void> {
  healthVerifiedAt = 0;
  await checkBackendHealth();
}
