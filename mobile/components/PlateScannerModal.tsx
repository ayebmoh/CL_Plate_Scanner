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

const FIRST_SAMPLE_MS = 250;
const IDLE_SAMPLE_MS = 520;
const TRACKING_SAMPLE_MS = 260;
const DETECTION_THRESHOLD = 0.4;
// Two matching frames are the normal confirmation. A very clear single frame
// may still lock immediately, but the bar is high enough that a stray box does
// not fire the shutter.
const INSTANT_LOCK_CONFIDENCE = 0.85;
const MIN_PLATE_SIZE_RATIO = 0.03;
const STABLE_HITS = 2;
const MAX_HITS = 3;
const HIT_IOU = 0.15;
const MAX_MISSES = 4;
const DETECTION_FRAME_SIZE = 384;
const ZOOM_RETRY_CONFIDENCE = 0.75;
const ZOOM_REGION_PADDING = 0.55;
// Match the network input exactly: the crop is resized once, then letterboxed
// with scale 1, so no second resample blurs the plate.
const ZOOM_INPUT_SIZE = 384;
const CENTER_CROP_RATIO = 0.66;
const UPLOAD_LONG_EDGE = 1_920;
// If the detector has not confirmed a plate by then, the shutter appears so the
// user can take the photo manually instead of waiting indefinitely.
const MANUAL_FALLBACK_MS = 6_000;
const GUIDE_WIDTH_RATIO = 0.86;
const GUIDE_ASPECT = 4.2;
// The final reticle is the backend's box padded only slightly, then held for a
// beat so the user sees it land exactly on the plate before the result opens.
const CONFIRM_PADDING = 8;
const CONFIRM_HOLD_MS = 380;
const TOAST_MS = 3_400;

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

/**
 * Grow a box by `pad` of its own size on every side, clamped to the image.
 * A generous pad is deliberate: an oblique plate often shows up as a corner or
 * a skewed sliver, so the retry crop has to include the whole plate plus some
 * surrounding car body to give the detector context.
 */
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
  // Longest side, not width: a plate turned away from the sensor projects as a
  // narrow, tall shape and a width-only gate throws those detections away.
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
  const [torch, setTorch] = useState(false);
  const [lockedRect, setLockedRect] = useState<Rect | null>(null);
  const [currentDetectionBox, setCurrentDetectionBox] = useState<Rect | null>(null);
  const [frozenUri, setFrozenUri] = useState<string | null>(null);
  const [reading, setReading] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [showShutter, setShowShutter] = useState(false);
  const [scanRun, setScanRun] = useState(0);
  const [toast, setToast] = useState<{ text: string; manual: boolean } | null>(null);

  const busyRef = useRef(false);
  const lockedRef = useRef(false);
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
    lockedRef.current = false;
    hitRef.current = null;
    lastBoxRef.current = null;
    missRef.current = 0;
    setLockedRect(null);
    setFrozenUri(null);
    setReading(false);
    setConfirming(false);
    setShowShutter(true);
  }, []);

  const resetScanner = useCallback(() => {
    busyRef.current = false;
    lockedRef.current = false;
    hitRef.current = null;
    lastBoxRef.current = null;
    missRef.current = 0;
    sampleErrorRef.current = 0;
    manualRequestRef.current = false;
    unreadableRef.current = 0;
    startedRef.current = Date.now();
    setLockedRect(null);
    setFrozenUri(null);
    setReading(false);
    setConfirming(false);
    setTorch(false);
    setShowShutter(false);
    clearToast();
  }, [clearToast]);

  useEffect(() => {
    if (visible) {
      resetScanner();
    } else if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, [resetScanner, visible]);

  useEffect(() => {
    if (!visible) {
      setShowShutter(false);
      return;
    }
    const timer = setTimeout(() => setShowShutter(true), MANUAL_FALLBACK_MS);
    return () => clearTimeout(timer);
  }, [visible]);

  useEffect(
    () => () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (timerRef.current) clearTimeout(timerRef.current);
    },
    [],
  );

  const publishCapture = useCallback(
    async (shot: CameraCapturedPicture, detectorConfidence: number | null): Promise<boolean> => {
      setReading(true);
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
        // The app now owns this file: it needs it for the result preview and for
        // the "Enter the plate" fallback, which uploads the same photo with the
        // corrected text. The app deletes it when the next capture replaces it.
        handedOff = true;
        if (outcome.ok) {
          // Show the reticle only now, driven by the backend's own box, so it
          // lands on the plate that was actually read instead of a local guess.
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
            setReading(false);
            setConfirming(true);
            setLockedRect(padPreviewRect(rect, CONFIRM_PADDING, layout.width, layout.height));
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
            repeated ? "Still not clear — enter the plate instead" : "Couldn't read that plate — try again",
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

  useEffect(() => {
    if (!visible || !cameraReady || !detector || layout.width === 0 || layout.height === 0) {
      return;
    }
    let cancelled = false;

    const sample = async () => {
      if (cancelled || busyRef.current || lockedRef.current) return;
      const camera = cameraRef.current;
      if (!camera) {
        // The native view can still be attaching right after the modal reopens.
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
        if (cancelled || lockedRef.current) return;

        // The full-frame pass is cheap, but at 384 px a distant or angled plate
        // is only a few pixels wide inside the network. When it is weak or
        // missing, retry on a crop of the full-resolution still so the plate
        // fills the model input instead of being thrown away after a low score.
        // Two crops at most: the first is a coarse guess, the second tightens
        // around whatever the first found. A strong wide read skips both.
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

        for (let attempt = 0; attempt < 2; attempt += 1) {
          if (isUsableDetection(best) && best.confidence >= ZOOM_RETRY_CONFIDENCE) break;
          const region = hintBox
            ? padRegion(hintBox, hintPad, snapshot.width, snapshot.height)
            : centerRegion(snapshot.width, snapshot.height, CENTER_CROP_RATIO);
          let zoomed: PlateDetection | null = null;
          try {
            zoomed = await detectPlateInRegion(
              detector,
              snapshot.uri,
              region,
              snapshot.width,
              snapshot.height,
              ZOOM_INPUT_SIZE,
            );
          } catch {
            // Cropping is best effort. If the device rejects the crop, keep
            // whatever the full-frame pass already found instead of dropping
            // the whole sample.
            break;
          }
          if (cancelled || lockedRef.current) return;
          if (!zoomed) break;
          if (!best || zoomed.confidence > best.confidence) best = zoomed;
          const nextHint = denormalizeBox(
            normalizeBox(zoomed.box, zoomed.imageWidth, zoomed.imageHeight),
            snapshot.width,
            snapshot.height,
          );
          // If the crop did not move the box, a second crop would repeat the
          // exact same inference; stop here.
          if (hintBox && normalizedBoxIoU(nextHint, hintBox) > 0.9) break;
          hintBox = nextHint;
          hintPad = ZOOM_REGION_PADDING;
        }

        // Keep sampling at the fast cadence whenever anything is on screen,
        // even a weak read, and remember it as the seed for the next sample.
        if (best) {
          nextDelay = TRACKING_SAMPLE_MS;
          lastBoxRef.current = normalizeBox(best.box, best.imageWidth, best.imageHeight);
        }

        const detection = isUsableDetection(best) ? best : null;

        if (!detection) {
          missRef.current += 1;
          // Decay instead of resetting: one bad frame in a shaky sequence must
          // not wipe the progress the scanner has already built up.
          const previous = hitRef.current;
          if (previous) {
            const decayed = previous.count - 1;
            hitRef.current = decayed > 0 ? { ...previous, count: decayed } : null;
          }
          if (missRef.current >= MAX_MISSES) {
            hitRef.current = null;
            lastBoxRef.current = null;
          }
          // Nothing is drawn until a plate is confirmed, so there is no
          // flickering box or "hold steady" text to clear here.
          return;
        }

        missRef.current = 0;
        sampleErrorRef.current = 0;
        nextDelay = TRACKING_SAMPLE_MS;
        const normalized = normalizeBox(
          detection.box,
          detection.imageWidth,
          detection.imageHeight,
        );
        lastBoxRef.current = normalized;
        const previous = hitRef.current;
        // A looser IoU tolerance (and normalised boxes) keeps a moving/oblique
        // plate on the same hit streak while the hand drifts.
        const samePlate = previous !== null && normalizedBoxIoU(previous.box, normalized) > HIT_IOU;
        const count = samePlate ? Math.min(MAX_HITS, previous.count + 1) : 1;
        hitRef.current = { box: normalized, count };

        // Only a confirmed plate triggers the capture. The reticle is not drawn
        // here: it appears later, from the backend's verified box, so a local
        // false positive can never put the border on the wrong part of the car.
        const shouldLock = count >= STABLE_HITS || detection.confidence >= INSTANT_LOCK_CONFIDENCE;
        if (!shouldLock) return;

        lockedRef.current = true;
        const full = await camera.takePictureAsync({
          quality: 0.95,
          shutterSound: false,
          exif: false,
        });
        if (cancelled) return;
        if (!full) {
          lockedRef.current = false;
          return;
        }
        await publishCapture(full, detection.confidence);
      } catch {
        // Camera frames fail occasionally on both platforms. Keep sampling
        // quietly; only surface a message if it keeps happening.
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
        if (!cancelled && !lockedRef.current) {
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

  const captureManually = useCallback(async () => {
    if (!cameraReady || lockedRef.current) return;
    if (busyRef.current) {
      // A sample is in flight; run the manual capture as soon as it finishes.
      manualRequestRef.current = true;
      return;
    }
    const camera = cameraRef.current;
    if (!camera) return;
    busyRef.current = true;
    lockedRef.current = true;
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
        // Restart the sampling loop; the previous chain stopped at the lock.
        setScanRun((value) => value + 1);
      }
    } catch {
      lockedRef.current = false;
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

  const viewfinder = lockedRect ?? guideRect;
  const hint = showShutter
    ? "Tap the shutter when the plate is framed"
    : "Position the plate inside the frame";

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
          onCameraReady={() => setCameraReady(true)}
          onMountError={(event) => {
            onError(`Could not start the camera: ${event.message}`);
            onClose();
          }}
        />

        {frozenUri && (
          <Image source={{ uri: frozenUri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
        )}

        {layout.width > 0 && (
          <DetectionFrame target={viewfinder} locked={lockedRect !== null} />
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
          {reading || confirming ? " " : hint}
        </Text>

        <View style={styles.bottomBar}>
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

          <View style={styles.shutterSlot}>
            {showShutter && !reading ? (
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
    paddingTop: Platform.OS === "android" ? 30 : 54,
    paddingHorizontal: 18,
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
    backgroundColor: "rgba(8,14,16,0.78)",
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
    bottom: Platform.OS === "android" ? 30 : 46,
    paddingHorizontal: 34,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  sideAction: { width: 72, alignItems: "center", gap: 5 },
  sideIconWrap: {
    width: 40,
    height: 40,
    borderRadius: 20,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(10,14,16,0.55)",
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(255,255,255,0.2)",
  },
  sideIcon: { color: "#FFFFFF", fontSize: 17 },
  sideLabel: { color: "rgba(255,255,255,0.6)", fontSize: 10.5, fontWeight: "600", letterSpacing: 0.2 },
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
