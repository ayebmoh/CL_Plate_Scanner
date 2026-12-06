import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ActivityIndicator,
  Image,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { CameraView, type CameraCapturedPicture } from "expo-camera";
import * as ImageManipulator from "expo-image-manipulator";
import { StatusBar } from "expo-status-bar";

import { DetectionFrame } from "./DetectionFrame";
import {
  detectPlateFrame,
  detectPlateInRegion,
  detectionToPreviewRect,
  normalizedBoxIoU,
  removeTemporaryImage,
  resizeAction,
  type PlateBox,
  type PlateDetection,
  type PlateDetectorSession,
  type Rect,
} from "../services/plateDetector";
import type { CaptureOutcome, ScanCapture, SelectedPhoto } from "../types/scan";

const FIRST_SAMPLE_MS = 120;
const IDLE_SAMPLE_MS = 320;
const TRACKING_SAMPLE_MS = 140;
const DETECTION_THRESHOLD = 0.35;
const INSTANT_LOCK_CONFIDENCE = 0.82;
const MIN_PLATE_SIZE_RATIO = 0.025;
const STABLE_HITS = 2;
const MAX_HITS = 3;
const HIT_IOU = 0.15;
const MAX_MISSES = 4;
const DETECTION_FRAME_SIZE = 320;
const ZOOM_RETRY_CONFIDENCE = 0.7;
const ZOOM_REGION_PADDING = 0.55;
const ZOOM_INPUT_SIZE = 384;
const CENTER_CROP_RATIO = 0.66;
const UPLOAD_LONG_EDGE = 1_920;
const MANUAL_FALLBACK_MS = 5_000;
const GUIDE_WIDTH_RATIO = 0.86;
const GUIDE_ASPECT = 4.2;
const DETECT_PADDING = 10;
const CONFIRM_HOLD_MS = 250;
const TOAST_MS = 3_000;
const MIN_ZOOM = 1;
const MAX_ZOOM = 3;
const ZOOM_DAMPENING = 0.45;
const ZOOM_STEP = 0.05;
const ANDROID_NAV_BAR_PX = 60;

function normalizeBox(box: PlateBox, width: number, height: number): PlateBox {
  return {
    x1: box.x1 / width,
    y1: box.y1 / height,
    x2: box.x2 / width,
    y2: box.y2 / height,
  };
}

function denormalizeBox(box: PlateBox, width: number, height: number): PlateBox {
  return {
    x1: box.x1 * width,
    y1: box.y1 * height,
    x2: box.x2 * width,
    y2: box.y2 * height,
  };
}

function padRegion(box: PlateBox, pad: number, imageWidth: number, imageHeight: number): Rect {
  const boxWidth = Math.abs(box.x2 - box.x1);
  const boxHeight = Math.abs(box.y2 - box.y1);
  const left = Math.max(0, Math.min(box.x1, box.x2) - boxWidth * pad);
  const top = Math.max(0, Math.min(box.y1, box.y2) - boxHeight * pad);
  const right = Math.min(imageWidth, Math.max(box.x1, box.x2) + boxWidth * pad);
  const bottom = Math.min(imageHeight, Math.max(box.y1, box.y2) + boxHeight * pad);
  return { x: left, y: top, width: right - left, height: bottom - top };
}

function centerRegion(imageWidth: number, imageHeight: number, ratio: number): Rect {
  const width = imageWidth * ratio;
  const height = imageHeight * ratio;
  return { x: (imageWidth - width) / 2, y: (imageHeight - height) / 2, width, height };
}

function padPreviewRect(rect: Rect, pad: number, limitWidth: number, limitHeight: number): Rect {
  const left = Math.max(0, rect.x - pad);
  const top = Math.max(0, rect.y - pad);
  const right = Math.min(limitWidth, rect.x + rect.width + pad);
  const bottom = Math.min(limitHeight, rect.y + rect.height + pad);
  return { x: left, y: top, width: Math.max(1, right - left), height: Math.max(1, bottom - top) };
}

function isUsableDetection(detection: PlateDetection | null): detection is PlateDetection {
  if (!detection) return false;
  const width = Math.abs(detection.box.x2 - detection.box.x1);
  const height = Math.abs(detection.box.y2 - detection.box.y1);
  const aspectRatio = width / height;
  if (aspectRatio < 2.0 || aspectRatio > 8.0) return false;
  return (
    detection.confidence >= DETECTION_THRESHOLD &&
    Math.max(width, height) / detection.imageWidth >= MIN_PLATE_SIZE_RATIO
  );
}

type Props = {
  visible: boolean;
  detector: PlateDetectorSession | null;
  onClose: () => void;
  /** Resolves only when the backend actually returned plate text. */
  onCapture: (capture: ScanCapture) => Promise<CaptureOutcome>;
  onOpenGallery: () => void;
  /** Close the scanner and let the user type the plate by hand. */
  onEnterPlate: () => void;
  onError: (message: string) => void;
};

export function PlateScannerModal({
  visible,
  detector,
  onClose,
  onCapture,
  onOpenGallery,
  onEnterPlate,
  onError,
}: Props) {
  const cameraRef = useRef<CameraView>(null);
  const [layout, setLayout] = useState({ width: 0, height: 0 });
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraMaxZoom, setCameraMaxZoom] = useState(MAX_ZOOM);
  const [zoom, setZoom] = useState(MIN_ZOOM);
  const [torch, setTorch] = useState(false);

  const initialDistanceRef = useRef(0);
  const initialZoomRef = useRef(MIN_ZOOM);

  const [detectedRect, setDetectedRect] = useState<Rect | null>(null);
  const [lockedRect, setLockedRect] = useState<Rect | null>(null);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [reading, setReading] = useState(false);
  const [scanRun, setScanRun] = useState(0);
  const [toast, setToast] = useState<{ text: string; manual: boolean } | null>(null);

  const busyRef = useRef(false);
  const hitRef = useRef<{ box: PlateBox; count: number } | null>(null);
  const lastBoxRef = useRef<PlateBox | null>(null);
  const missRef = useRef(0);
  const sampleErrorRef = useRef(0);
  const manualRequestRef = useRef(false);
  const unreadableRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const startedRef = useRef(Date.now());
  const onCaptureRef = useRef(onCapture);
  const onErrorRef = useRef(onError);
  const onCloseRef = useRef(onClose);
  const captureManuallyRef = useRef<() => Promise<void>>(async () => {});

  useEffect(() => {
    onCaptureRef.current = onCapture;
    onErrorRef.current = onError;
    onCloseRef.current = onClose;
  }, [onCapture, onClose, onError]);

  const showToast = useCallback((text: string, manual = false, duration = TOAST_MS) => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setToast({ text, manual });
    toastTimerRef.current = setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, duration);
  }, []);

  const clearToast = useCallback(() => {
    if (toastTimerRef.current) {
      clearTimeout(toastTimerRef.current);
      toastTimerRef.current = null;
    }
    setToast(null);
  }, []);

  const returnToLiveView = useCallback(() => {
    hitRef.current = null;
    lastBoxRef.current = null;
    missRef.current = 0;
    setDetectedRect(null);
    setLockedRect(null);
    setFrozenUri(null);
    setCapturing(false);
    setReading(false);
  }, []);

  const resetScanner = useCallback(() => {
    busyRef.current = false;
    hitRef.current = null;
    lastBoxRef.current = null;
    missRef.current = 0;
    sampleErrorRef.current = 0;
    manualRequestRef.current = false;
    unreadableRef.current = 0;
    startedRef.current = Date.now();
    setDetectedRect(null);
    setLockedRect(null);
    setFrozenUri(null);
    setCapturing(false);
    setReading(false);
    setTorch(false);
    setZoom(MIN_ZOOM);
    clearToast();
  }, [clearToast]);

  useEffect(() => {
    if (visible) {
      resetScanner();
      setCameraReady(false);
    } else {
      if (timerRef.current) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      busyRef.current = false;
      setDetectedRect(null);
      setLockedRect(null);
      setFrozenUri(null);
      setCapturing(false);
      setReading(false);
    }
  }, [resetScanner, visible]);

  useEffect(
    () => () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (timerRef.current) clearTimeout(timerRef.current);
    },
    [],
  );

  const handleTouchStart = useCallback(
    (event: any) => {
      const touches = event.nativeEvent.touches;
      if (touches.length === 2) {
        const t1 = touches[0];
        const t2 = touches[1];
        const dx = t2.pageX - t1.pageX;
        const dy = t2.pageY - t1.pageY;
        initialDistanceRef.current = Math.hypot(dx, dy);
        initialZoomRef.current = zoom;
      }
    },
    [zoom],
  );

  const handleTouchMove = useCallback(
    (event: any) => {
      const touches = event.nativeEvent.touches;
      if (touches.length === 2 && initialDistanceRef.current > 0) {
        const t1 = touches[0];
        const t2 = touches[1];
        const dx = t2.pageX - t1.pageX;
        const dy = t2.pageY - t1.pageY;
        const distance = Math.hypot(dx, dy);
        const scale = distance / initialDistanceRef.current;
        const rawZoom = initialZoomRef.current * scale;
        const dampenedZoom = initialZoomRef.current + (rawZoom - initialZoomRef.current) * ZOOM_DAMPENING;
        const newZoom = Math.min(Math.max(dampenedZoom, MIN_ZOOM), cameraMaxZoom);
        if (Math.abs(newZoom - zoom) >= ZOOM_STEP) {
          setZoom(newZoom);
        }
      }
    },
    [cameraMaxZoom, zoom],
  );

  const handleTouchEnd = useCallback(() => {
    initialDistanceRef.current = 0;
  }, []);

  const publishCapture = useCallback(
    async (shot: CameraCapturedPicture, detectorConfidence: number | null): Promise<boolean> => {
      setCapturing(true);
      setFrozenUri(shot.uri);
      let uploadUri: string | null = null;
      let handedOff = false;
      try {
        const upload = await ImageManipulator.manipulateAsync(
          shot.uri,
          [resizeAction(shot.width, shot.height, UPLOAD_LONG_EDGE)],
          { compress: 0.85, format: ImageManipulator.SaveFormat.JPEG },
        );
        uploadUri = upload.uri;
        setFrozenUri(upload.uri);
        const photo: SelectedPhoto = {
          uri: upload.uri,
          fileName: `plate-${Date.now()}.jpg`,
          mimeType: "image/jpeg",
          width: upload.width,
          height: upload.height,
        };
        const outcome = await onCaptureRef.current({
          photo,
          detectorConfidence,
          scanId: `scan_${Date.now().toString(36)}`,
          elapsedMs: Date.now() - startedRef.current,
        });
        handedOff = true;
        if (outcome.ok) {
          const confirmed = outcome.plate;
          if (confirmed && layout.width > 0 && layout.height > 0) {
            const rect = detectionToPreviewRect(
              {
                confidence: 1,
                box: confirmed.box,
                imageWidth: confirmed.imageWidth,
                imageHeight: confirmed.imageHeight,
              },
              layout.width,
              layout.height,
            );
            setCapturing(false);
            setReading(true);
            setLockedRect(padPreviewRect(rect, DETECT_PADDING, layout.width, layout.height));
            await new Promise<void>((resolve) => {
              setTimeout(resolve, CONFIRM_HOLD_MS);
            });
          }
          onCloseRef.current();
          return true;
        }
        unreadableRef.current += 1;
        returnToLiveView();
        if (outcome.reason === "unreadable") {
          const repeated = unreadableRef.current >= 2;
          showToast(
            repeated
              ? "No clear plate found — move closer and take a sharper photo"
              : "No plate detected — move closer and try again",
            repeated,
          );
        } else {
          showToast("Can't reach the reader — check the connection");
        }
        return false;
      } catch (cause) {
        returnToLiveView();
        onErrorRef.current(
          cause instanceof Error ? cause.message : "Could not read the captured photo.",
        );
        return false;
      } finally {
        await removeTemporaryImage(shot.uri);
        if (uploadUri && !handedOff) await removeTemporaryImage(uploadUri);
      }
    },
    [layout.height, layout.width, returnToLiveView, showToast],
  );

  const captureManually = useCallback(async () => {
    if (!cameraReady || busyRef.current) return;
    if (manualRequestRef.current) return;
    const camera = cameraRef.current;
    if (!camera) return;
    busyRef.current = true;
    clearToast();
    try {
      const full = await camera.takePictureAsync({
        quality: 0.95,
        shutterSound: false,
        exif: false,
      });
      if (!full) throw new Error("The camera did not return a photo.");
      const ok = await publishCapture(full, null);
      if (!ok) {
        busyRef.current = false;
        setScanRun((value) => value + 1);
      }
    } catch {
      busyRef.current = false;
      showToast("Couldn't take the photo — try again");
    }
  }, [cameraReady, clearToast, publishCapture, showToast]);

  useEffect(() => {
    captureManuallyRef.current = captureManually;
  }, [captureManually]);

  const guideRect = useMemo<Rect>(() => {
    const width = layout.width * GUIDE_WIDTH_RATIO;
    const height = Math.min(
      Math.max(width / GUIDE_ASPECT, 76),
      Math.max(76, layout.height * 0.26),
    );
    return {
      x: (layout.width - width) / 2,
      y: layout.height * 0.42 - height / 2,
      width,
      height,
    };
  }, [layout.height, layout.width]);

  const viewfinder = lockedRect ?? detectedRect ?? guideRect;
  const hasDetection = detectedRect !== null || lockedRect !== null;
  const hint = hasDetection ? "Plate detected — capturing…" : "Position the plate inside the frame";

  useEffect(() => {
    if (!visible || !cameraReady || !detector || layout.width === 0 || layout.height === 0) return;
    let cancelled = false;

    const sample = async () => {
      if (cancelled || busyRef.current) return;
      const camera = cameraRef.current;
      if (!camera) {
        if (!cancelled) timerRef.current = setTimeout(() => void sample(), 400);
        return;
      }

      busyRef.current = true;
      let snapshotUri: string | null = null;
      let smallUri: string | null = null;
      let nextDelay = IDLE_SAMPLE_MS;

      try {
        const snapshot = await camera.takePictureAsync({
          quality: 0.8,
          shutterSound: false,
          exif: false,
        });
        if (cancelled || !snapshot) return;
        snapshotUri = snapshot.uri;

        const small = await ImageManipulator.manipulateAsync(
          snapshot.uri,
          [resizeAction(snapshot.width, snapshot.height, DETECTION_FRAME_SIZE)],
          { compress: 0.6, format: ImageManipulator.SaveFormat.JPEG },
        );
        smallUri = small.uri;

        const wide = await detectPlateFrame(detector, small.uri);
        if (cancelled) return;

        let best = wide;
        let hintBox = wide
          ? denormalizeBox(
              normalizeBox(wide.box, wide.imageWidth, wide.imageHeight),
              snapshot.width,
              snapshot.height,
            )
          : lastBoxRef.current
            ? denormalizeBox(lastBoxRef.current, snapshot.width, snapshot.height)
            : null;
        let hintPad = wide ? ZOOM_REGION_PADDING : ZOOM_REGION_PADDING * 2;

        for (let attempt = 0; attempt < 1; attempt += 1) {
          if (isUsableDetection(best) && best.confidence >= ZOOM_RETRY_CONFIDENCE) break;
          const region = hintBox
            ? padRegion(hintBox, hintPad, snapshot.width, snapshot.height)
            : centerRegion(snapshot.width, snapshot.height, CENTER_CROP_RATIO);
          const zoomed = await detectPlateInRegion(
            detector,
            snapshot.uri,
            region,
            snapshot.width,
            snapshot.height,
            ZOOM_INPUT_SIZE,
          ).catch(() => null);
          if (cancelled) return;
          if (!zoomed) break;
          if (!best || zoomed.confidence > best.confidence) best = zoomed;

          const nextHint = denormalizeBox(
            normalizeBox(zoomed.box, zoomed.imageWidth, zoomed.imageHeight),
            snapshot.width,
            snapshot.height,
          );
          if (hintBox && normalizedBoxIoU(nextHint, hintBox) > 0.9) break;
          hintBox = nextHint;
          hintPad = ZOOM_REGION_PADDING;
        }

        if (best) {
          nextDelay = TRACKING_SAMPLE_MS;
          lastBoxRef.current = normalizeBox(best.box, best.imageWidth, best.imageHeight);
        }

        const detection = isUsableDetection(best) ? best : null;

        if (!detection) {
          missRef.current += 1;
          const previous = hitRef.current;
          if (previous) {
            const decayed = previous.count - 1;
            hitRef.current = decayed > 0 ? { ...previous, count: decayed } : null;
          }
          if (missRef.current >= MAX_MISSES) {
            hitRef.current = null;
            lastBoxRef.current = null;
            setDetectedRect(null);
          }
          return;
        }

        missRef.current = 0;
        nextDelay = TRACKING_SAMPLE_MS;
        const normalized = normalizeBox(detection.box, detection.imageWidth, detection.imageHeight);
        lastBoxRef.current = normalized;

        const previous = hitRef.current;
        const samePlate = previous !== null && normalizedBoxIoU(previous.box, normalized) > HIT_IOU;
        const count = samePlate ? Math.min(MAX_HITS, previous.count + 1) : 1;
        hitRef.current = { box: normalized, count };

        const previewRect = detectionToPreviewRect(detection, layout.width, layout.height);
        setDetectedRect(padPreviewRect(previewRect, DETECT_PADDING, layout.width, layout.height));

        const shouldCapture =
          count >= STABLE_HITS || detection.confidence >= INSTANT_LOCK_CONFIDENCE;
        if (!shouldCapture) return;

        const full = await camera.takePictureAsync({
          quality: 0.95,
          shutterSound: false,
          exif: false,
        });
        if (cancelled || !full) return;
        await publishCapture(full, detection.confidence);
      } catch {
        sampleErrorRef.current += 1;
        if (sampleErrorRef.current === 3) {
          showToast("The camera is struggling — you can take the photo manually");
        }
      } finally {
        await removeTemporaryImage(smallUri);
        await removeTemporaryImage(snapshotUri);
        busyRef.current = false;
        if (!cancelled && manualRequestRef.current) {
          manualRequestRef.current = false;
          await captureManuallyRef.current();
          return;
        }
        if (!cancelled && !reading) {
          timerRef.current = setTimeout(() => void sample(), nextDelay);
        }
      }
    };

    timerRef.current = setTimeout(() => void sample(), FIRST_SAMPLE_MS);
    return () => {
      cancelled = true;
      if (timerRef.current) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [
    cameraReady,
    detector,
    layout.height,
    layout.width,
    publishCapture,
    scanRun,
    showToast,
    visible,
  ]);

  const bottomPadding = Platform.OS === "android" ? ANDROID_NAV_BAR_PX : 24;

  return (
    <Modal
      visible={visible}
      animationType="fade"
      statusBarTranslucent
      onRequestClose={onClose}
      hardwareAccelerated
    >
      <StatusBar style="light" />
      <View
        style={styles.root}
        onLayout={(event) => {
          const { width, height } = event.nativeEvent.layout;
          setLayout({ width, height });
        }}
      >
        <CameraView
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          facing="back"
          mode="picture"
          enableTorch={torch}
          animateShutter={false}
          responsiveOrientationWhenOrientationLocked
          zoom={zoom > MIN_ZOOM ? zoom : undefined}
          onCameraReady={() => {
            setCameraReady(true);
          }}
          onTouchStart={handleTouchStart}
          onTouchMove={handleTouchMove}
          onTouchEnd={handleTouchEnd}
          onMountError={(event) => {
            onError(`Could not start the camera: ${event.message}`);
            onClose();
          }}
        />

        {frozenUri && (
          <Image source={{ uri: frozenUri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
        )}

        {layout.width > 0 && hasDetection && (
          <DetectionFrame target={viewfinder} active={true} />
        )}

        <View style={styles.topBar}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Close scanner"
            hitSlop={12}
            onPress={onClose}
            style={styles.iconButton}
          >
            <Text style={styles.closeIcon}>✕</Text>
          </Pressable>
          <View style={styles.titleWrap} pointerEvents="none">
            <Text style={styles.title}>Scan plate</Text>
          </View>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={torch ? "Turn flashlight off" : "Turn flashlight on"}
            accessibilityState={{ selected: torch }}
            hitSlop={12}
            onPress={() => setTorch((value) => !value)}
            style={[styles.iconButton, torch && styles.iconButtonActive]}
          >
            <Text style={[styles.flashIcon, torch && styles.flashIconActive]}>⚡</Text>
          </Pressable>
        </View>

        {reading && (
          <View pointerEvents="none" style={styles.readingWrap}>
            <View style={styles.readingCard}>
              <ActivityIndicator color="#F2F5F6" size="small" />
              <Text style={styles.readingText}>Reading plate</Text>
            </View>
          </View>
        )}

        {!reading && toast && (
          <View style={styles.toast} accessibilityLiveRegion="polite">
            <Text style={styles.toastText}>{toast.text}</Text>
            {toast.manual && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Enter the plate manually"
                hitSlop={12}
                onPress={onEnterPlate}
                style={({ pressed }) => ({ opacity: pressed ? 0.7 : 1 })}
              >
                <Text style={styles.toastAction}>Enter plate</Text>
              </Pressable>
            )}
          </View>
        )}

        <Text pointerEvents="none" style={styles.hint}>
          {capturing ? " " : hint}
        </Text>

        <View style={[styles.bottomBar, { paddingBottom: bottomPadding }]}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Choose a photo from the gallery"
            onPress={onOpenGallery}
            style={styles.sideAction}
          >
            <View style={styles.sideIconWrap}>
              <Text style={styles.sideIcon}>📷</Text>
            </View>
            <Text style={styles.sideLabel}>Gallery</Text>
          </Pressable>

          <View style={styles.shutterSlot}>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Take the plate photo now"
              onPress={() => void captureManually()}
              style={({ pressed }) => [styles.shutterRing, pressed && styles.shutterPressed]}
            >
              <View style={styles.shutterCore} />
            </Pressable>
          </View>

          <View style={styles.sideAction} />
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#000000" },
  topBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    paddingTop: Platform.OS === "android" ? 24 : 44,
    paddingHorizontal: 18,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  titleWrap: { position: "absolute", left: 0, right: 0, bottom: 2, alignItems: "center" },
  title: { color: "#FFFFFF", fontSize: 15, fontWeight: "600", letterSpacing: 0.2 },
  iconButton: {
    width: 44,
    height: 44,
    borderRadius: 22,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(255,255,255,0.12)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.25)",
  },
  iconButtonActive: { backgroundColor: "rgba(255,215,0,0.95)", borderColor: "rgba(255,215,0,0.95)" },
  closeIcon: { color: "#FFFFFF", fontSize: 18, fontWeight: "600" },
  flashIcon: { color: "#FFFFFF", fontSize: 18 },
  flashIconActive: { color: "#000000", fontSize: 18 },
  readingWrap: { position: "absolute", left: 0, right: 0, top: "48%", alignItems: "center" },
  readingCard: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    paddingHorizontal: 16,
    paddingVertical: 11,
    borderRadius: 22,
    backgroundColor: "rgba(0,0,0,0.7)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.2)",
  },
  readingText: { color: "#FFFFFF", fontSize: 13, fontWeight: "600", letterSpacing: 0.2 },
  toast: {
    position: "absolute",
    left: 24,
    right: 24,
    bottom: 150,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 10,
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 18,
    backgroundColor: "rgba(0,0,0,0.8)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.15)",
  },
  toastText: { color: "#FFFFFF", fontSize: 12.5, fontWeight: "500", flexShrink: 1 },
  toastAction: { color: "#6EF3C0", fontSize: 12.5, fontWeight: "700" },
  hint: {
    position: "absolute",
    left: 24,
    right: 24,
    bottom: 114,
    color: "rgba(255,255,255,0.7)",
    fontSize: 12,
    fontWeight: "500",
    textAlign: "center",
    letterSpacing: 0.2,
  },
  bottomBar: {
    position: "absolute",
    left: 0,
    right: 0,
    bottom: 0,
    paddingHorizontal: 24,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  sideAction: { width: 72, alignItems: "center", gap: 6 },
  sideIconWrap: {
    width: 44,
    height: 44,
    borderRadius: 22,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(255,255,255,0.12)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.25)",
  },
  sideIcon: { color: "#FFFFFF", fontSize: 18 },
  sideLabel: { color: "rgba(255,255,255,0.7)", fontSize: 10.5, fontWeight: "600", letterSpacing: 0.2 },
  shutterSlot: { width: 80, height: 80, alignItems: "center", justifyContent: "center" },
  shutterRing: {
    width: 76,
    height: 76,
    borderRadius: 38,
    borderWidth: 4,
    borderColor: "#FFFFFF",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(255,255,255,0.2)",
  },
  shutterPressed: { opacity: 0.8, transform: [{ scale: 0.94 }] },
  shutterCore: { width: 56, height: 56, borderRadius: 28, backgroundColor: "#FFFFFF" },
});
