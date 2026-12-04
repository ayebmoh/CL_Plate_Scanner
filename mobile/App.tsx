import { useCallback, useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import { useCameraPermissions } from "expo-camera";
import { StatusBar } from "expo-status-bar";

import { ActionButton } from "./components/ActionButton";
import { FeedbackSheet, type FeedbackForm } from "./components/FeedbackSheet";
import { PlateScannerModal } from "./components/PlateScannerModal";
import { scanPlate, submitPlateFeedback, wakeBackend } from "./services/api";
import { loadPlateDetector, removeTemporaryImage, type PlateDetectorSession } from "./services/plateDetector";
import { flushFeedbackOutbox, flushScanOutbox, queueFeedback, queueScan } from "./services/outbox";
import type {
  CaptureOutcome,
  PlateKind,
  ScanCapture,
  ScanResponse,
  SelectedPhoto,
} from "./types/scan";

const REGION_LABELS: Record<PlateKind, string | null> = {
  tunisia_standard: "Tunisia",
  tunisia_fcr: "Tunisia",
  custom: null,
};

function kindForResult(result: ScanResponse | null): PlateKind {
  const compact = (result?.plate_number ?? "").replace(/\s+/g, "").toUpperCase();
  const region = (result?.region ?? "").toLowerCase();

  if (/^\d{1,3}T\d{1,4}$/.test(compact)) {
    return "tunisia_standard";
  }
  if (/^\d{1,6}N?$/.test(compact) && region.includes("tunisia")) {
    return "tunisia_fcr";
  }
  if (region.includes("tunisia")) {
    return "tunisia_standard";
  }
  return "custom";
}

export default function App() {
  const [photo, setPhoto] = useState<SelectedPhoto | null>(null);
  const [result, setResult] = useState<ScanResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scannerVisible, setScannerVisible] = useState(false);
  const [detector, setDetector] = useState<PlateDetectorSession | null>(null);
  const [detectorError, setDetectorError] = useState<string | null>(null);
  const [capture, setCapture] = useState<ScanCapture | null>(null);
  const [feedbackVisible, setFeedbackVisible] = useState(false);
  const [feedbackSaving, setFeedbackSaving] = useState(false);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [serverWaking, setServerWaking] = useState(false);
  const [serverReady, setServerReady] = useState(false);
  const [confirmSuccess, setConfirmSuccess] = useState(false);

  const detectorRef = useRef<PlateDetectorSession | null>(null);
  const requestIdRef = useRef(0);
  /** Temp upload owned by the app; freed when a new photo replaces it. */
  const scannerPhotoRef = useRef<string | null>(null);

  useEffect(() => {
    let mounted = true;
    loadPlateDetector()
      .then((session) => {
        if (!mounted) return;
        detectorRef.current = session;
        setDetector(session);
      })
      .catch((cause) => {
        if (!mounted) return;
        setDetectorError(
          cause instanceof Error ? cause.message : "Could not load the on-device plate detector.",
        );
      });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!banner) return;
    const timer = setTimeout(() => setBanner(null), 4_000);
    return () => clearTimeout(timer);
  }, [banner]);

  const runScan = useCallback(async (selected: SelectedPhoto): Promise<ScanResponse | null> => {
    const requestId = ++requestIdRef.current;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await scanPlate(selected);
      if (requestId !== requestIdRef.current) return null;
      setResult(response);
      return response;
    } catch (cause) {
      if (requestId !== requestIdRef.current) return null;
      await queueScan(selected).catch(() => false);
      setError(cause instanceof Error ? cause.message : "Could not scan this photo. It is saved and will retry.");
      return null;
    } finally {
      if (requestId === requestIdRef.current) setLoading(false);
    }
  }, []);

  const openScanner = useCallback(async () => {
    setError(null);
    setBanner(null);
    if (!detectorRef.current) {
      setError("The on-device detector is still loading. Try again in a moment.");
      return;
    }
    if (!permission?.granted) {
      const requested = await requestPermission();
      if (!requested.granted) {
        Alert.alert("Camera permission needed", "Allow camera access to scan a plate.");
        return;
      }
    }
    setScannerVisible(true);
  }, [permission?.granted, requestPermission]);

  const releaseScannerPhoto = useCallback(() => {
    const previous = scannerPhotoRef.current;
    scannerPhotoRef.current = null;
    if (previous) void removeTemporaryImage(previous);
  }, []);

  const handleCapture = useCallback(
    async (next: ScanCapture): Promise<CaptureOutcome> => {
      const previous = scannerPhotoRef.current;
      scannerPhotoRef.current = next.photo.uri;
      if (previous && previous !== next.photo.uri) void removeTemporaryImage(previous);
      setCapture(next);
      setPhoto(next.photo);
      setBanner(null);
      const response = await runScan(next.photo);
      if (!response) return { ok: false, reason: "network" };
      if (response.detected && response.plate_number) {
        const box = response.bounding_box;
        const imageWidth = next.photo.width ?? 0;
        const imageHeight = next.photo.height ?? 0;
        const plate =
          box && imageWidth > 0 && imageHeight > 0 ? { box, imageWidth, imageHeight } : null;
        return { ok: true, plate };
      }
      return { ok: false, reason: "unreadable" };
    },
    [runScan],
  );

  const choosePhoto = useCallback(async () => {
    const picked = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      quality: 0.9,
    });
    if (picked.canceled) return;
    const asset = picked.assets[0];
    const selected: SelectedPhoto = {
      uri: asset.uri,
      fileName: asset.fileName ?? `car-photo-${Date.now()}.jpg`,
      mimeType: asset.mimeType ?? "image/jpeg",
      width: asset.width,
      height: asset.height,
    };
    releaseScannerPhoto();
    setCapture(null);
    setPhoto(selected);
    setBanner(null);
    setFeedbackError(null);
    void runScan(selected);
  }, [releaseScannerPhoto, runScan]);

  const openFeedback = useCallback(() => {
    setFeedbackError(null);
    setFeedbackVisible(true);
  }, []);

  const enterPlateManually = useCallback(() => {
    setScannerVisible(false);
    openFeedback();
  }, [openFeedback]);

  const sendFeedback = useCallback(
    async (form: FeedbackForm, source: "confirmation" | "correction"): Promise<boolean> => {
      if (!photo || !result) return false;
      setFeedbackSaving(true);
      setFeedbackError(null);
      try {
        const receipt = await submitPlateFeedback(photo, {
          correctedPlate: form.correctedPlate,
          plateKind: form.plateKind,
          detected: result.detected,
          predictedPlate: result.plate_number,
          predictedRegion: result.region,
          predictedModel: result.recognizer,
          boundingBox: result.bounding_box,
          customCountry: form.customCountry,
          customPlateType: form.customPlateType,
          teamKey: form.teamKey,
          source,
          scanId: capture?.scanId,
          detectorConfidence: capture?.detectorConfidence ?? null,
          ocrConfidence: result.confidence,
          scanMs: capture?.elapsedMs ?? null,
        });
        setFeedbackVisible(false);
        if (receipt.duplicate_of) {
          setBanner("This scan was already saved. Thanks!");
        } else if (source === "confirmation") {
          setBanner("Scan confirmed. Thank you!");
        } else {
          setBanner("Correction saved for review. Thank you!");
        }
        if (source === "correction") {
          setResult((previous) =>
            previous
              ? {
                  ...previous,
                  plate_number: form.correctedPlate,
                  region: REGION_LABELS[form.plateKind] ?? previous.region,
                }
              : previous,
          );
        }
        return true;
      } catch (cause) {
        await queueFeedback(photo, {
          correctedPlate: form.correctedPlate,
          plateKind: form.plateKind,
          detected: result.detected,
          predictedPlate: result.plate_number,
          predictedRegion: result.region,
          predictedModel: result.recognizer,
          boundingBox: result.bounding_box,
          customCountry: form.customCountry,
          customPlateType: form.customPlateType,
          teamKey: form.teamKey,
          source,
          scanId: capture?.scanId,
          detectorConfidence: capture?.detectorConfidence ?? null,
          ocrConfidence: result.confidence,
          scanMs: capture?.elapsedMs ?? null,
        }).catch(() => false);
        setFeedbackError("Saved locally. It will retry when the server is awake.");
        setBanner("Saved locally. Will send automatically when connected.");
        if (source === "correction") setFeedbackVisible(true);
        return true;
      } finally {
        setFeedbackSaving(false);
      }
    },
    [capture, photo, result],
  );

  const confirmScan = useCallback(async () => {
    const plate = result?.plate_number;
    if (!plate) {
      openFeedback();
      return;
    }
    const kind = kindForResult(result);
    const region = (result?.region ?? "").trim();
    const confirmedPlate = kind === "tunisia_fcr"
      ? `${plate.replace(/[^0-9]/g, "").slice(0, 6)}N`
      : plate;

    const ok = await sendFeedback(
      {
        correctedPlate: confirmedPlate,
        plateKind: kind,
        customCountry: kind === "custom" ? region : "",
        customPlateType: kind === "custom" ? "Standard" : "",
        teamKey: "",
      },
      "confirmation",
    );
    if (ok) {
      setConfirmSuccess(true);
      // Reset the scanned image so the user starts with a clean slate.
      releaseScannerPhoto();
      setPhoto(null);
      setResult(null);
      setCapture(null);
      setError(null);
      setBanner(null);
    }
  }, [openFeedback, result, sendFeedback, releaseScannerPhoto]);

  const detectorReady = detector !== null;
  const hasResult = result !== null;
  const readablePlate = result?.detected && result.plate_number ? result.plate_number : null;

  useEffect(() => {
    let cancelled = false;
    const flush = async () => {
      if (cancelled) return;
      await flushScanOutbox((photo) => scanPlate(photo));
      await flushFeedbackOutbox((photo, feedback) => submitPlateFeedback(photo, feedback));
    };
    void flush();
    const interval = setInterval(() => void flush(), 60_000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return (
    <View style={styles.safe}>
      <StatusBar style="dark" />
      <ScrollView
        contentContainerStyle={styles.container}
        keyboardShouldPersistTaps="handled"
        automaticallyAdjustKeyboardInsets
      >
        <View style={styles.header}>
          <Text style={styles.kicker}>LIVE PLATE SCANNER</Text>
          <Text style={styles.title}>License Plate Scanner</Text>
          <Text style={styles.subtitle}>
            Point the camera at a car. The plate is detected on this phone, then read by the backend.
          </Text>
        </View>

        <View style={styles.heroCard}>
          {photo ? (
            <>
              <Image source={{ uri: photo.uri }} style={styles.preview} resizeMode="cover" />
              {loading && (
                <View style={styles.previewLoading}>
                  <ActivityIndicator color="#FFFFFF" />
                  <Text style={styles.previewLoadingText}>Reading the plate…</Text>
                </View>
              )}
              {!loading && result?.plate_number ? (
                <View style={styles.platePill}>
                  <Text style={styles.platePillText}>{result.plate_number}</Text>
                </View>
              ) : null}
            </>
          ) : (
            <View style={styles.emptyPreview}>
              <View style={styles.cameraGlyphWrap}>
                <Text style={styles.cameraGlyph}>▣</Text>
              </View>
              <Text style={styles.emptyTitle}>Ready to scan a plate</Text>
              <Text style={styles.emptyText}>
                The camera finds the plate locally. Only the captured photo is sent for reading.
              </Text>
            </View>
          )}
        </View>

        {/* Before the server is awake, only the wake button is shown. */}
        {!serverReady && (
          <View style={styles.actions}>
            <ActionButton
              title={serverWaking ? "Waking server…" : "Wake server"}
              onPress={() => {
                setServerWaking(true);
                setBanner("Waking the server — this can take up to two minutes on the first request…");
                wakeBackend()
                  .then(() => {
                    setServerReady(true);
                    setBanner("Server is ready. You can scan now.");
                  })
                  .catch((cause) => {
                    setError(cause instanceof Error ? cause.message : "Could not wake the server.");
                  })
                  .finally(() => setServerWaking(false));
              }}
              loading={serverWaking}
              disabled={serverWaking || loading}
            />
          </View>
        )}

        {/* Once the server is awake, show the scan actions stacked vertically. */}
        {serverReady && (
          <View style={styles.actions}>
            <ActionButton
              title="Scan with Camera"
              onPress={openScanner}
              disabled={!detectorReady || loading}
              loading={!detectorReady && !detectorError}
            />
            <ActionButton
              title="Choose from Gallery"
              onPress={choosePhoto}
              secondary
              disabled={loading}
            />
          </View>
        )}

        {detectorError && (
          <View style={styles.errorBox}>
            <Text style={styles.errorTitle}>Detector could not start</Text>
            <Text style={styles.errorText}>{detectorError}</Text>
          </View>
        )}

        {error && (
          <View style={styles.errorBox}>
            <Text style={styles.errorTitle}>Scan could not finish</Text>
            <Text style={styles.errorText}>{error}</Text>
          </View>
        )}

        {banner && (
          <View style={styles.banner}>
            <Text style={styles.bannerText}>{banner}</Text>
          </View>
        )}

        {hasResult && !loading && (
          <View style={styles.resultCard}>
            <Text style={styles.sectionLabel}>
              {readablePlate ? "PLATE READ" : "NEEDS ANOTHER LOOK"}
            </Text>
            {readablePlate ? (
              <>
                <Text style={styles.plateNumber}>{readablePlate}</Text>
                <View style={styles.metaRow}>
                  {result!.region ? (
                    <View style={styles.metaChip}>
                      <Text style={styles.metaChipText}>{result!.region}</Text>
                    </View>
                  ) : null}
                  {result!.confidence !== null ? (
                    <View style={styles.metaChip}>
                      <Text style={styles.metaChipText}>
                        OCR {(result!.confidence * 100).toFixed(0)}%
                      </Text>
                    </View>
                  ) : null}
                </View>
                {result!.cropped_image ? (
                  <Image
                    source={{ uri: result!.cropped_image }}
                    style={styles.crop}
                    resizeMode="contain"
                  />
                ) : null}
              </>
            ) : (
              <Text style={styles.emptyText}>
                The photo came through, but the plate text wasn&apos;t clear. Enter it below and it
                will be queued for review.
              </Text>
            )}

            <View style={styles.resultActions}>
              {readablePlate ? (
                <>
                  <ActionButton
                    title="Looks right"
                    onPress={confirmScan}
                    disabled={feedbackSaving}
                    loading={feedbackSaving}
                  />
                  <ActionButton
                    title="Fix the text"
                    onPress={openFeedback}
                    secondary
                    disabled={feedbackSaving}
                  />
                </>
              ) : (
                <ActionButton
                  title="Enter the plate"
                  onPress={openFeedback}
                  disabled={feedbackSaving}
                />
              )}
            </View>
          </View>
        )}

        {confirmSuccess && (
          <View style={styles.successPopup}>
            <View style={styles.successCard}>
              <Text style={styles.successIcon}>✔</Text>
              <Text style={styles.successTitle}>Scan confirmed</Text>
              <Text style={styles.successText}>
                Thank you — this plate has been saved for review.
              </Text>
              <ActionButton
                title="OK"
                onPress={() => setConfirmSuccess(false)}
              />
            </View>
          </View>
        )}

        <Text style={styles.footnote}>
          Every confirmation and correction helps the next model version — nothing is trained
          without review.
        </Text>
      </ScrollView>

      <PlateScannerModal
        visible={scannerVisible}
        detector={detector}
        onClose={() => setScannerVisible(false)}
        onCapture={handleCapture}
        onOpenGallery={() => {
          setScannerVisible(false);
          void choosePhoto();
        }}
        onEnterPlate={enterPlateManually}
        onError={(message) => setError(message)}
      />

      <FeedbackSheet
        visible={feedbackVisible}
        photo={photo}
        result={result}
        initialKind={kindForResult(result)}
        saving={feedbackSaving}
        error={feedbackError}
        onClose={() => {
          if (!feedbackSaving) setFeedbackVisible(false);
        }}
        onSubmit={(form) => void sendFeedback(form, "correction")}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: "#F4F7F8" },
  container: {
    flexGrow: 1,
    width: "100%",
    maxWidth: 560,
    alignSelf: "center",
    padding: 20,
    paddingTop: Platform.OS === "android" ? 24 : 12,
    gap: 14,
  },
  header: { gap: 6, marginBottom: 2 },
  kicker: { color: "#0D6570", fontSize: 11, fontWeight: "800", letterSpacing: 1.6 },
  title: { color: "#102A30", fontSize: 28, fontWeight: "800", letterSpacing: -0.6 },
  subtitle: { color: "#61757A", fontSize: 14, lineHeight: 21 },
  heroCard: {
    backgroundColor: "#FFFFFF",
    borderRadius: 20,
    borderWidth: 1,
    borderColor: "#E0E8EA",
    overflow: "hidden",
    minHeight: 260,
    justifyContent: "center",
  },
  preview: { width: "100%", height: 260, backgroundColor: "#E8EFF0" },
  previewLoading: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: "rgba(6,32,38,0.5)",
    alignItems: "center",
    justifyContent: "center",
    gap: 10,
  },
  previewLoadingText: { color: "#FFFFFF", fontSize: 13, fontWeight: "700" },
  platePill: {
    position: "absolute",
    left: 12,
    bottom: 12,
    backgroundColor: "rgba(9,32,26,0.82)",
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  platePillText: {
    color: "#9CF7DF",
    fontSize: 16,
    fontWeight: "800",
    letterSpacing: 1.4,
  },
  emptyPreview: { minHeight: 260, alignItems: "center", justifyContent: "center", padding: 26, gap: 8 },
  cameraGlyphWrap: {
    width: 56,
    height: 56,
    borderRadius: 18,
    backgroundColor: "#E5F4F2",
    alignItems: "center",
    justifyContent: "center",
  },
  cameraGlyph: { fontSize: 28, color: "#0D6570" },
  emptyTitle: { color: "#244047", fontWeight: "800", fontSize: 16 },
  emptyText: { color: "#75888C", fontSize: 13, textAlign: "center", lineHeight: 20 },
  actions: {
    flexDirection: "column",
    gap: 10,
    marginBottom: 4,
  },
  banner: {
    backgroundColor: "#E7F7EF",
    borderColor: "#BFE8D4",
    borderWidth: 1,
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 11,
  },
  bannerText: { color: "#126B4B", fontSize: 13, fontWeight: "700", textAlign: "center" },
  resultCard: {
    backgroundColor: "#FFFFFF",
    borderRadius: 18,
    padding: 20,
    alignItems: "center",
    gap: 10,
    borderWidth: 1,
    borderColor: "#E0E8EA",
  },
  sectionLabel: { color: "#0D6570", fontSize: 11, fontWeight: "800", letterSpacing: 1.4 },
  plateNumber: {
    color: "#102A30",
    fontSize: 30,
    fontWeight: "800",
    letterSpacing: 1.6,
    textAlign: "center",
  },
  metaRow: { flexDirection: "row", gap: 8, flexWrap: "wrap", justifyContent: "center" },
  metaChip: {
    backgroundColor: "#F1F6F6",
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  metaChipText: { color: "#5C7378", fontSize: 11, fontWeight: "700" },
  crop: { width: "100%", height: 92, backgroundColor: "#F4F7F8", borderRadius: 10 },
  resultActions: { alignSelf: "stretch", gap: 8, marginTop: 4 },
  errorBox: {
    backgroundColor: "#FFF0EF",
    borderColor: "#F4C7C3",
    borderWidth: 1,
    padding: 14,
    borderRadius: 12,
    gap: 4,
  },
  errorTitle: { color: "#962E26", fontWeight: "700" },
  errorText: { color: "#7A3C37", lineHeight: 20 },
  successPopup: {
    position: "absolute",
    inset: 0,
    backgroundColor: "rgba(16,42,48,0.45)",
    alignItems: "center",
    justifyContent: "center",
    zIndex: 100,
  },
  successCard: {
    backgroundColor: "#FFFFFF",
    borderRadius: 20,
    padding: 26,
    alignItems: "center",
    gap: 14,
    width: "88%",
    maxWidth: 340,
    elevation: 8,
    shadowColor: "#000000",
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.16,
    shadowRadius: 16,
    borderWidth: 1,
    borderColor: "#E0E8EA",
  },
  successIcon: { fontSize: 48, color: "#126B4B" },
  successTitle: { color: "#102A30", fontSize: 20, fontWeight: "800", textAlign: "center" },
  successText: { color: "#61757A", fontSize: 14, textAlign: "center", lineHeight: 21 },
  footnote: { color: "#859498", textAlign: "center", fontSize: 12, marginTop: 2 },
});
