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
// A confident single detection captures immediately; weaker detections need two
// matching frames so a stray box never triggers the shutter.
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
// If no plate is confirmed by then, the manual shutter appears.
const MANUAL_FALLBACK_MS = 5_000;
const GUIDE_WIDTH_RATIO = 0.86;
const GUIDE_ASPECT = 4.2;
const DETECT_PADDING = 10;
const CONFIRM_HOLD_MS = 250;
const TOAST_MS = 3_000;
const MIN_ZOOM = 1;
const MAX_ZOOM = 3;
const ZOOM_STEP = 0.5;
// Extra bottom padding so Android's navigation buttons never hide the shutter.
const ANDROID_NAV_BAR_PX = 60;

/** Box in 0..1 coordinates, so hits survive changes of capture resolution. */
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

  // The border the user sees right after the local detector finds a plate.
  const [detectedRect, setDetectedRect] = useState<Rect | null>(null);
  // The final reticle drawn while the backend reads the captured photo.
  const [lockedRect, setLockedRect] = useState<Rect | null>(null);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [reading, setReading] = useState(false);
  const [showShutter, setShowShutter] = useState(false);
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
    setShowShutter(true);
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
    setShowShutter(false);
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
          // Draw the final reticle from the backend's own box so the border
          // lands exactly on the plate the server actually read.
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
      setShowShutter(true);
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
  const hint = showShutter
    ? "Tap the shutter when the plate is framed"
    : hasDetection
      ? "Plate detected — capturing…"
      : "Position the plate inside the frame";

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

        // Show the border immediately on the detected plate so the user sees
        // exactly where the detector is looking.
        const previewRect = detectionToPreviewRect(detection, layout.width, layout.height);
        setDetectedRect(padPreviewRect(previewRect, DETECT_PADDING, layout.width, layout.height));

        // Capture automatically when confident enough or on a second hit.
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
          setShowShutter(true);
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
    cameraMaxZoom,
    detector,
    layout.height,
    layout.width,
    publishCapture,
    scanRun,
    showToast,
    visible,
  ]);

  const bottomPadding = Platform.OS === "android" ? ANDROID_NAV_BAR_PX : 20;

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
          zoom={zoom}
          animateShutter={false}
          responsiveOrientationWhenOrientationLocked
          onCameraReady={() => {
            setCameraReady(true);
          }}
          onMountError={(event) => {
            onError(`Could not start the camera: ${event.message}`);
            onClose();
          }}
        />

        {frozenUri && (
          <Image source={{ uri: frozenUri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
        )}

        {layout.width > 0 && (
          <DetectionFrame target={viewfinder} active={hasDetection} />
        )}

        <View style={styles.topBar}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Close scanner"
            hitSlop={8}
            onPress={onClose}
            style={({ pressed }) => [styles.iconButton, pressed && styles.pressed]}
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
            hitSlop={8}
            onPress={() => setTorch((value) => !value)}
            style={({ pressed }) => [
              styles.iconButton,
              torch && styles.iconButtonActive,
              pressed && styles.pressed,
            ]}
          >
            <Text style={[styles.torchIcon, torch && styles.torchIconActive]}>☀</Text>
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
                hitSlop={8}
                onPress={onEnterPlate}
                style={({ pressed }) => pressed && styles.pressed}
              >
                <Text style={styles.toastAction}>Enter plate</Text>
              </Pressable>
            )}
          </View>
        )}

        <Text pointerEvents="none" style={styles.hint}>
          {reading || capturing ? " " : hint}
        </Text>

        <View style={[styles.bottomBar, { paddingBottom: bottomPadding }]}>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Choose a photo from the gallery"
            onPress={onOpenGallery}
            style={({ pressed }) => [styles.sideAction, pressed && styles.pressed]}
          >
            <View style={styles.sideIconWrap}>
              <Text style={styles.sideIcon}>▤</Text>
            </View>
            <Text style={styles.sideLabel}>Gallery</Text>
          </Pressable>

          <View style={styles.zoomControls}>
            <Pressable
              accessibilityLabel="Zoom out"
              onPress={() => setZoom((v) => Math.max(v - ZOOM_STEP, MIN_ZOOM))}
              style={styles.zoomButton}
            >
              <Text style={styles.zoomText}>−</Text>
            </Pressable>
            <Text style={styles.zoomValue}>{zoom.toFixed(1)}×</Text>
            <Pressable
              accessibilityLabel="Zoom in"
              onPress={() => setZoom((v) => Math.min(v + ZOOM_STEP, cameraMaxZoom))}
              style={styles.zoomButton}
            >
              <Text style={styles.zoomText}>+</Text>
            </Pressable>
          </View>

          <View style={styles.shutterSlot}>
            {showShutter && !reading && !capturing ? (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Take the plate photo now"
                onPress={() => void captureManually()}
                style={({ pressed }) => [styles.shutterRing, pressed && styles.shutterPressed]}
              >
                <View style={styles.shutterCore} />
              </Pressable>
            ) : null}
          </View>

          <View style={styles.sideAction} />
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#05090A" },
  pressed: { opacity: 0.6 },
  topBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    paddingTop: Platform.OS === "android" ? 24 : 44,
    paddingHorizontal: 16,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  titleWrap: { position: "absolute", left: 0, right: 0, bottom: 2, alignItems: "center" },
  title: { color: "rgba(255,255,255,0.92)", fontSize: 14, fontWeight: "600", letterSpacing: 0.3 },
  iconButton: {
    width: 42,
    height: 42,
    borderRadius: 21,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(10,14,16,0.55)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.22)",
  },
  iconButtonActive: { backgroundColor: "rgba(110,243,192,0.92)", borderColor: "rgba(110,243,192,0.92)" },
  closeIcon: { color: "#FFFFFF", fontSize: 17, fontWeight: "500", marginTop: -1 },
  torchIcon: { color: "#FFFFFF", fontSize: 17 },
  torchIconActive: { color: "#06241C" },
  readingWrap: { position: "absolute", left: 0, right: 0, top: "48%", alignItems: "center" },
  readingCard: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    paddingHorizontal: 16,
    paddingVertical: 11,
    borderRadius: 22,
    backgroundColor: "rgba(8,14,16,0.8)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.16)",
  },
  readingText: { color: "#F2FFFB", fontSize: 13, fontWeight: "600", letterSpacing: 0.2 },
  toast: {
    position: "absolute",
    left: 24,
    right: 24,
    bottom: 172,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 10,
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 18,
    backgroundColor: "rgba(8,14,16,0.82)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.16)",
  },
  toastText: { color: "rgba(255,255,255,0.9)", fontSize: 12.5, fontWeight: "500", flexShrink: 1 },
  toastAction: { color: "#6EF3C0", fontSize: 12.5, fontWeight: "700" },
  hint: {
    position: "absolute",
    left: 24,
    right: 24,
    bottom: 132,
    color: "rgba(255,255,255,0.62)",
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
    paddingHorizontal: 20,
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
    backgroundColor: "rgba(10,14,16,0.55)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.2)",
  },
  sideIcon: { color: "#FFFFFF", fontSize: 18 },
  sideLabel: { color: "rgba(255,255,255,0.6)", fontSize: 10.5, fontWeight: "600", letterSpacing: 0.2 },
  zoomControls: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    backgroundColor: "rgba(10,14,16,0.55)",
    borderRadius: 22,
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.2)",
  },
  zoomButton: {
    width: 32,
    height: 32,
    borderRadius: 16,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(255,255,255,0.1)",
  },
  zoomText: { color: "#FFFFFF", fontSize: 16, fontWeight: "800" },
  zoomValue: { color: "rgba(255,255,255,0.9)", fontSize: 13, fontWeight: "700", marginHorizontal: 4 },
  shutterSlot: { width: 76, height: 76, alignItems: "center", justifyContent: "center" },
  shutterRing: {
    width: 72,
    height: 72,
    borderRadius: 36,
    borderWidth: 3,
    borderColor: "rgba(255,255,255,0.92)",
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(0,0,0,0.12)",
  },
  shutterPressed: { opacity: 0.7, transform: [{ scale: 0.96 }] },
  shutterCore: { width: 54, height: 54, borderRadius: 27, backgroundColor: "#FFFFFF" },
});
