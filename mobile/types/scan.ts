export type PlateBox = { x1: number; y1: number; x2: number; y2: number };

export type ScanResponse = {
  detected: boolean;
  plate_number: string | null;
  confidence: number | null;
  region: string | null;
  recognizer?: string | null;
  model_version?: string | null;
  bounding_box: PlateBox | null;
  cropped_image: string | null;
  scan_id?: string | null;
  processing_ms?: number | null;
};

export type SelectedPhoto = {
  uri: string;
  fileName: string;
  mimeType: string;
  width?: number;
  height?: number;
};

export type PlateKind = "tunisia_standard" | "tunisia_fcr" | "qatar" | "uae" | "custom";

/** Metadata captured by the live scanner and attached to the scan + feedback. */
export type ScanCapture = {
  photo: SelectedPhoto;
  detectorConfidence: number | null;
  scanId: string;
  elapsedMs: number;
};

/**
 * Result of a camera capture round-trip. The scanner keeps running unless the
 * backend actually returned plate text, so a low-quality frame never dead-ends
 * on a "no plate found" screen.
 *
 * `plate` is the backend's own detection box in upload pixels. The scanner draws
 * its final overlay from this box, so the border always sits on the plate the
 * server actually read instead of a locally guessed box.
 */
export type CaptureOutcome =
  | {
      ok: true;
      plate: { box: PlateBox; imageWidth: number; imageHeight: number } | null;
    }
  | { ok: false; reason: "unreadable" | "network" };
