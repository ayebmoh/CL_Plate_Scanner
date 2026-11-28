import { useCallback, useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  Platform,
  Pressable,
  SafeAreaView,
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
import { scanPlate, submitPlateFeedback } from "./services/api";
import { loadPlateDetector, removeTemporaryImage, type PlateDetectorSession } from "./services/plateDetector";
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
  qatar: "Qatar",
  uae: "United Arab Emirates",
  custom: null,
};

function kindForResult(result: ScanResponse | null): PlateKind {
  const region = (result?.region ?? "").toLowerCase();
  if (region.includes("tunisia")) return "tunisia_standard";
  if (region.includes("qatar")) return "qatar";
  if (region.includes("emirates") || region === "uae") return "uae";
  // The Tunisian OCR path writes "123T4567" and a strong format match is enough
  // to confirm it even when the region field was dropped.
  if (/^\d{1,3}T\d{4}$/i.test((result?.plate_number ?? "").replace(/\s+/g, ""))) {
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

  const detectorRef = useRef<PlateDetectorSession | null>(null);
  const requestIdRef = useRef(0);
  const autoOpenedRef = useRef(false);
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

  // Returning users already granted camera access, so open straight into the
  // live scanner. Detection starts on its own; there is nothing to tap.
  useEffect(() => {
    if (autoOpenedRef.current || !detector || !permission?.granted) return;
    autoOpenedRef.current = true;
    setScannerVisible(true);
  }, [detector, permission?.granted]);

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
      setError(cause instanceof Error ? cause.message : "Could not scan this photo.");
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
        // The scanner draws the final reticle from this box and closes itself,
        // so the border matches the plate the backend actually read.
        const box = response.bounding_box;
        const imageWidth = next.photo.width ?? 0;
        const imageHeight = next.photo.height ?? 0;
        const plate =
          box && imageWidth > 0 && imageHeight > 0 ? { box, imageWidth, imageHeight } : null;
        return { ok: true, plate };
      }
      // The camera stays open. A bad frame is a retry, not a dead-end screen.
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

  const reset = useCallback(() => {
    requestIdRef.current += 1;
    releaseScannerPhoto();
    setPhoto(null);
    setResult(null);
    setError(null);
    setLoading(false);
    setCapture(null);
    setBanner(null);
    setFeedbackError(null);
  }, [releaseScannerPhoto]);

  const scanAgain = useCallback(() => {
    reset();
    void openScanner();
  }, [openScanner, reset]);

  const openFeedback = useCallback(() => {
    setFeedbackError(null);
    setFeedbackVisible(true);
  }, []);

  const enterPlateManually = useCallback(() => {
    setScannerVisible(false);
    openFeedback();
  }, [openFeedback]);

  const sendFeedback = useCallback(
    async (form: FeedbackForm, source: "confirmation" | "correction") => {
      if (!photo || !result) return;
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
      } catch (cause) {
        setFeedbackError(
          cause instanceof Error ? cause.message : "Could not submit this correction.",
        );
        // A confirmation fails without showing its own form, so reopen the sheet
        // with the error visible (for example to enter a missing team key).
        if (source === "confirmation") setFeedbackVisible(true);
      } finally {
        setFeedbackSaving(false);
      }
    },
    [capture, photo, result],
  );

  const confirmScan = useCallback(() => {
    const plate = result?.plate_number;
    if (!plate) {
      openFeedback();
      return;
    }
    const kind = kindForResult(result);
    const region = (result?.region ?? "").trim();
    // A known country is enough to accept the read. Only a plate with no region
    // at all needs the sheet, because the feedback row would be unlabeled.
    if (kind === "custom" && !region) {
      openFeedback();
      return;
    }
    void sendFeedback(
      {
        correctedPlate: plate,
        plateKind: kind,
        customCountry: kind === "custom" ? region : "",
        customPlateType: kind === "custom" ? "Standard" : "",
        teamKey: "",
      },
      "confirmation",
    );
  }, [openFeedback, result, sendFeedback]);

  const detectorReady = detector !== null;
  const hasResult = result !== null;
  const readablePlate = result?.detected && result.plate_number ? result.plate_number : null;

  return (
    <SafeAreaView style={styles.safe}>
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
                  <Text style={styles.previewLoadingText}>Reading the plate...</Text>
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

        <View style={styles.actions}>
          <ActionButton
            title={detectorReady ? "Scan with Camera" : detectorError ? "Camera unavailable" : "Loading detector..."}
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

        {(hasResult || error) && !loading && (
          <Pressable
            onPress={scanAgain}
            style={({ pressed }) => [styles.ghostButton, pressed && styles.ghostPressed]}
          >
            <Text style={styles.ghostText}>Scan another car</Text>
          </Pressable>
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
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: "#F4F7F8" },
  container: {
    flexGrow: 1,
    width: "100%",
    maxWidth: 560,
    alignSelf: "center",
    padding: 22,
    paddingTop: Platform.OS === "android" ? 28 : 12,
    gap: 16,
  },
  header: { gap: 6, marginBottom: 2 },
  kicker: { color: "#0D6570", fontSize: 11, fontWeight: "800", letterSpacing: 1.6 },
  title: { color: "#102A30", fontSize: 29, fontWeight: "800", letterSpacing: -0.6 },
  subtitle: { color: "#61757A", fontSize: 14, lineHeight: 21 },
  heroCard: {
    backgroundColor: "#FFFFFF",
    borderRadius: 20,
    borderWidth: 1,
    borderColor: "#E0E8EA",
    overflow: "hidden",
    minHeight: 230,
    justifyContent: "center",
  },
  preview: { width: "100%", height: 250, backgroundColor: "#E8EFF0" },
  previewLoading: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: "rgba(6,32,38,0.55)",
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
  emptyPreview: { minHeight: 230, alignItems: "center", justifyContent: "center", padding: 26, gap: 8 },
  cameraGlyphWrap: {
    width: 54,
    height: 54,
    borderRadius: 18,
    backgroundColor: "#E5F4F2",
    alignItems: "center",
    justifyContent: "center",
  },
  cameraGlyph: { fontSize: 26, color: "#0D6570" },
  emptyTitle: { color: "#244047", fontWeight: "800", fontSize: 16 },
  emptyText: { color: "#75888C", fontSize: 13, textAlign: "center", lineHeight: 20 },
  actions: { gap: 10 },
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
    fontSize: 28,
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
  crop: { width: "100%", height: 88, backgroundColor: "#F4F7F8", borderRadius: 10 },
  resultActions: { alignSelf: "stretch", gap: 8, marginTop: 4 },
  ghostButton: { minHeight: 44, alignItems: "center", justifyContent: "center" },
  ghostPressed: { opacity: 0.6 },
  ghostText: { color: "#61757A", fontSize: 14, fontWeight: "700" },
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
  footnote: { color: "#859498", textAlign: "center", fontSize: 12, marginTop: 2 },
});
