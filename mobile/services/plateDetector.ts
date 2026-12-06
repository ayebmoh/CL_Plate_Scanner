import { Asset } from "expo-asset";
import { File } from "expo-file-system";
import * as ImageManipulator from "expo-image-manipulator";
import * as jpeg from "jpeg-js";
import * as ort from "onnxruntime-react-native";

const INPUT_SIZE = 384;
const MAX_FRAME_SIZE = 640;
const MIN_DETECTION_CONFIDENCE = 0.2;
// License plates are wide rectangles. Filter out square signs, tall posters,
// and other non-plate detections by rejecting anything outside a plate-like
// aspect ratio (width / height between 2.0 and 8.0).
const MIN_PLATE_ASPECT_RATIO = 2.0;
const MAX_PLATE_ASPECT_RATIO = 8.0;
const MODEL_ASSET = require("../assets/plate-detector-yolo-v9-t-384.onnx");

export type PlateBox = { x1: number; y1: number; x2: number; y2: number };
export type PlateDetection = {
  confidence: number;
  box: PlateBox;
  imageWidth: number;
  imageHeight: number;
};
export type Rect = { x: number; y: number; width: number; height: number };

let detectorPromise: Promise<ort.InferenceSession> | null = null;

export type PlateDetectorSession = ort.InferenceSession;

export function loadPlateDetector(): Promise<ort.InferenceSession> {
  if (!detectorPromise) {
    detectorPromise = (async () => {
      const asset = Asset.fromModule(MODEL_ASSET);
      await asset.downloadAsync();
      if (!asset.localUri) throw new Error("Could not load the bundled plate detector.");
      return ort.InferenceSession.create(asset.localUri, { executionProviders: ["cpu"] });
    })().catch((error) => {
      detectorPromise = null;
      throw error;
    });
  }
  return detectorPromise;
}

export function resizeAction(
  width: number,
  height: number,
  maxSize = MAX_FRAME_SIZE,
): { resize: { width?: number; height?: number } } {
  if (width >= height) return { resize: { width: maxSize } };
  return { resize: { height: maxSize } };
}

function letterboxRgb(image: jpeg.RawImageData<Uint8Array>) {
  const { width, height, data } = image;
  const scale = Math.min(INPUT_SIZE / width, INPUT_SIZE / height);
  const resizedWidth = Math.round(width * scale);
  const resizedHeight = Math.round(height * scale);
  const padX = (INPUT_SIZE - resizedWidth) / 2;
  const padY = (INPUT_SIZE - resizedHeight) / 2;
  const left = Math.round(padX - 0.1);
  const top = Math.round(padY - 0.1);
  const plane = INPUT_SIZE * INPUT_SIZE;
  const tensorData = new Float32Array(plane * 3);
  tensorData.fill(114 / 255);

  for (let y = 0; y < resizedHeight; y += 1) {
    const sourceY = Math.max(0, Math.min(height - 1, (y + 0.5) / scale - 0.5));
    const y0 = Math.floor(sourceY);
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = sourceY - y0;
    for (let x = 0; x < resizedWidth; x += 1) {
      const sourceX = Math.max(0, Math.min(width - 1, (x + 0.5) / scale - 0.5));
      const x0 = Math.floor(sourceX);
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = sourceX - x0;
      const source00 = (y0 * width + x0) * 4;
      const source01 = (y0 * width + x1) * 4;
      const source10 = (y1 * width + x0) * 4;
      const source11 = (y1 * width + x1) * 4;
      const outputPixel = (y + top) * INPUT_SIZE + x + left;

      for (let channel = 0; channel < 3; channel += 1) {
        const upper = data[source00 + channel] * (1 - fx) + data[source01 + channel] * fx;
        const lower = data[source10 + channel] * (1 - fx) + data[source11 + channel] * fx;
        tensorData[channel * plane + outputPixel] = (upper * (1 - fy) + lower * fy) / 255;
      }
    }
  }

  return { tensorData, scale, padX, padY };
}

export async function detectPlateFrame(
  session: ort.InferenceSession,
  imageUri: string,
): Promise<PlateDetection | null> {
  const bytes = await new File(imageUri).bytes();
  const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 48 });
  const { tensorData, scale, padX, padY } = letterboxRgb(decoded);
  const input = new ort.Tensor("float32", tensorData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const output = outputs[session.outputNames[0]];
  if (!output || !(output.data instanceof Float32Array)) return null;

  const values = output.data;
  let best: PlateDetection | null = null;
  for (let offset = 0; offset + 6 < values.length; offset += 7) {
    const confidence = values[offset + 6];
    if (values[offset] !== 0 || confidence < MIN_DETECTION_CONFIDENCE) continue;
    const box = {
      x1: Math.max(0, (values[offset + 1] - padX) / scale),
      y1: Math.max(0, (values[offset + 2] - padY) / scale),
      x2: Math.min(decoded.width, (values[offset + 3] - padX) / scale),
      y2: Math.min(decoded.height, (values[offset + 4] - padY) / scale),
    };
    if (box.x2 <= box.x1 || box.y2 <= box.y1) continue;
    // Only accept plate-shaped detections: wide rectangles, not squares or
    // tall objects like street signs or posters.
    const boxWidth = box.x2 - box.x1;
    const boxHeight = box.y2 - box.y1;
    const aspectRatio = boxWidth / boxHeight;
    if (aspectRatio < MIN_PLATE_ASPECT_RATIO || aspectRatio > MAX_PLATE_ASPECT_RATIO) continue;
    if (!best || confidence > best.confidence) {
      best = { confidence, box, imageWidth: decoded.width, imageHeight: decoded.height };
    }
  }
  return best;
}

export type ImageRegion = { x: number; y: number; width: number; height: number };

/**
 * Re-run the detector on a crop of the full-resolution still.
 *
 * The model input is a fixed 384 px, so a plate that occupies a small slice of
 * the frame (because the phone is far away or the plate is turned away from the
 * sensor) is only a handful of pixels wide inside the network. Cropping the
 * region first means the same 384 px input is filled by the plate itself, which
 * recovers most oblique/off-centre plates that the full-frame pass scores at
 * ~0.3–0.7 and then drops.
 *
 * The returned box is remapped into the coordinates of the original still, so
 * the caller can treat it exactly like a full-frame detection.
 */
export async function detectPlateInRegion(
  session: ort.InferenceSession,
  imageUri: string,
  region: ImageRegion,
  imageWidth: number,
  imageHeight: number,
  maxSize = MAX_FRAME_SIZE,
): Promise<PlateDetection | null> {
  const originX = Math.max(0, Math.min(imageWidth - 1, Math.round(region.x)));
  const originY = Math.max(0, Math.min(imageHeight - 1, Math.round(region.y)));
  const width = Math.max(0, Math.min(imageWidth - originX, Math.round(region.width)));
  const height = Math.max(0, Math.min(imageHeight - originY, Math.round(region.height)));
  // A crop smaller than this cannot hold a readable plate and is not worth an
  // extra decode + inference pass.
  if (width < 24 || height < 16) return null;
  // If the padded region still covers almost the whole frame there is no zoom
  // to gain, so skip the wasted second pass.
  if ((width * height) / (imageWidth * imageHeight) >= 0.9) return null;

  const cropped = await ImageManipulator.manipulateAsync(
    imageUri,
    [
      { crop: { originX, originY, width, height } },
      resizeAction(width, height, maxSize),
    ],
    { compress: 0.92, format: ImageManipulator.SaveFormat.JPEG },
  );

  try {
    const detection = await detectPlateFrame(session, cropped.uri);
    if (!detection || !cropped.width || !cropped.height) return null;
    const scaleX = width / cropped.width;
    const scaleY = height / cropped.height;
    return {
      confidence: detection.confidence,
      box: {
        x1: originX + detection.box.x1 * scaleX,
        y1: originY + detection.box.y1 * scaleY,
        x2: originX + detection.box.x2 * scaleX,
        y2: originY + detection.box.y2 * scaleY,
      },
      imageWidth,
      imageHeight,
    };
  } finally {
    await removeTemporaryImage(cropped.uri);
  }
}

export async function removeTemporaryImage(uri?: string | null): Promise<void> {
  if (!uri || !uri.startsWith("file://")) return;
  try {
    await new File(uri).delete();
  } catch {
    // Camera and image-manipulator cache cleanup is best effort.
  }
}

/**
 * Map a detection box from the captured still back onto the on-screen preview.
 * The preview fills its container (`cover`), so the still is scaled uniformly and
 * the overflow is cropped equally on both sides. This keeps the overlay glued to
 * the plate while the phone moves.
 */
export function detectionToPreviewRect(
  detection: PlateDetection,
  previewWidth: number,
  previewHeight: number,
): Rect {
  const scale = Math.max(
    previewWidth / detection.imageWidth,
    previewHeight / detection.imageHeight,
  );
  const offsetX = (previewWidth - detection.imageWidth * scale) / 2;
  const offsetY = (previewHeight - detection.imageHeight * scale) / 2;
  const left = detection.box.x1 * scale + offsetX;
  const top = detection.box.y1 * scale + offsetY;
  return {
    x: left,
    y: top,
    width: Math.max(1, (detection.box.x2 - detection.box.x1) * scale),
    height: Math.max(1, (detection.box.y2 - detection.box.y1) * scale),
  };
}

/** IoU for two boxes that share the same pixel coordinate space. */
export function normalizedBoxIoU(a: PlateBox, b: PlateBox): number {
  const ax1 = Math.min(a.x1, a.x2);
  const ay1 = Math.min(a.y1, a.y2);
  const ax2 = Math.max(a.x1, a.x2);
  const ay2 = Math.max(a.y1, a.y2);
  const bx1 = Math.min(b.x1, b.x2);
  const by1 = Math.min(b.y1, b.y2);
  const bx2 = Math.max(b.x1, b.x2);
  const by2 = Math.max(b.y1, b.y2);
  const intersectionWidth = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const intersectionHeight = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const intersection = intersectionWidth * intersectionHeight;
  const union =
    (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection;
  return union > 0 ? intersection / union : 0;
}

export function boxIoU(a: PlateBox, b: PlateBox, width: number, height: number): number {
  const ax1 = a.x1 / width;
  const ay1 = a.y1 / height;
  const ax2 = a.x2 / width;
  const ay2 = a.y2 / height;
  const bx1 = b.x1 / width;
  const by1 = b.y1 / height;
  const bx2 = b.x2 / width;
  const by2 = b.y2 / height;
  const intersectionWidth = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const intersectionHeight = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const intersection = intersectionWidth * intersectionHeight;
  const union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection;
  return union > 0 ? intersection / union : 0;
}
