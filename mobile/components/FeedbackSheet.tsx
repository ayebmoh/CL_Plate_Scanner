import { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";

import type { PlateKind, ScanResponse, SelectedPhoto } from "../types/scan";

export type FeedbackForm = {
  correctedPlate: string;
  plateKind: PlateKind;
  customCountry: string;
  customPlateType: string;
  teamKey: string;
};

type Props = {
  visible: boolean;
  photo: SelectedPhoto | null;
  result: ScanResponse | null;
  initialKind: PlateKind;
  saving: boolean;
  error: string | null;
  onClose: () => void;
  onSubmit: (form: FeedbackForm) => void;
};

const KINDS: { id: PlateKind; label: string }[] = [
  { id: "tunisia_standard", label: "Tunisia · T" },
  { id: "tunisia_fcr", label: "Tunisia · FCR" },
  { id: "custom", label: "Other country" },
];

const COUNTRIES = [
  "Tunisia",
  "Algeria",
  "Morocco",
  "Qatar",
  "United Arab Emirates",
  "Germany",
  "France",
  "Italy",
];

const HINTS: Record<PlateKind, string> = {
  tunisia_standard: "1–3 digits, the fixed T, then 1–4 digits.",
  tunisia_fcr: "Enter 1–6 digits, followed by the fixed N.",
  custom: "Type the plate exactly as printed. Choose or enter the country.",
};

type PlateFields = { left: string; right: string; serial: string; freeText: string };

function digitsOnly(value: string, max: number): string {
  return value.replace(/\D/g, "").slice(0, max);
}

/**
 * Split a detected reading into the fields of the chosen plate kind. Tunisian
 * plates are rebuilt from parts so the T / N marker is always present, while
 * every other country keeps the text exactly as typed.
 */
function fieldsFor(kind: PlateKind, raw: string): PlateFields {
  const compact = raw.toUpperCase().replace(/[^0-9A-Z]/g, "");
  if (kind === "tunisia_standard") {
    const match = compact.match(/^(\d{1,3})T(\d{1,4})$/);
    if (match) return { left: match[1], right: match[2], serial: "", freeText: "" };
    const separator = compact.indexOf("T");
    if (separator > 0) {
      return {
        left: digitsOnly(compact.slice(0, separator), 3),
        right: digitsOnly(compact.slice(separator + 1), 4),
        serial: "",
        freeText: "",
      };
    }
    const digits = compact.replace(/\D/g, "");
    // A read that dropped the T still lands in the right fields instead of
    // forcing the user to retype the whole plate.
    return { left: digits.slice(0, 3), right: digits.slice(3, 7), serial: "", freeText: "" };
  }
  if (kind === "tunisia_fcr") {
    const match = compact.match(/^([0-9]{1,6})N*$/);
    return {
      left: "",
      right: "",
      serial: match ? match[1] : compact.replace(/\D/g, "").slice(0, 6),
      freeText: "",
    };
  }
  return { left: "", right: "", serial: "", freeText: raw.trim() };
}

export function FeedbackSheet({
  visible,
  photo,
  result,
  initialKind,
  saving,
  error,
  onClose,
  onSubmit,
}: Props) {
  const primaryInputRef = useRef<React.ComponentRef<typeof TextInput>>(null);
  const [kind, setKind] = useState<PlateKind>(initialKind);
  const [left, setLeft] = useState("");
  const [right, setRight] = useState("");
  const [serial, setSerial] = useState("");
  const [freeText, setFreeText] = useState("");
  const [country, setCountry] = useState("");
  const [plateType, setPlateType] = useState("");
  const [teamKey, setTeamKey] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    if (!visible) return;
    const fields = fieldsFor(initialKind, result?.plate_number ?? "");
    setKind(initialKind);
    setLeft(fields.left);
    setRight(fields.right);
    setSerial(fields.serial);
    setFreeText(fields.freeText);
    setCountry(initialKind === "custom" ? (result?.region ?? "") : "");
    setPlateType(initialKind === "custom" ? "Standard" : "");
    setAdvanced(false);
    setLocalError(null);
  }, [initialKind, result, visible]);

  // The sheet is opened to correct something, so put the caret in the most
  // likely field once the slide animation has settled.
  useEffect(() => {
    if (!visible) return;
    const timer = setTimeout(() => primaryInputRef.current?.focus(), 300);
    return () => clearTimeout(timer);
  }, [visible]);

  const composed =
    kind === "tunisia_standard"
      ? left || right
        ? `${left}T${right}`
        : ""
      : kind === "tunisia_fcr"
        ? serial
          ? `${serial}N`
          : ""
        : freeText.trim();

  const selectKind = (next: PlateKind) => {
    if (next === kind) return;
    setKind(next);
    const fields = fieldsFor(next, composed);
    setLeft(fields.left);
    setRight(fields.right);
    setSerial(fields.serial);
    setFreeText(fields.freeText);
    if (next === "custom") setAdvanced(true);
    setLocalError(null);
  };

  const useDetected = () => {
    const fields = fieldsFor(kind, result?.plate_number ?? "");
    setLeft(fields.left);
    setRight(fields.right);
    setSerial(fields.serial);
    setFreeText(fields.freeText);
    setLocalError(null);
  };

  const submit = () => {
    if (!composed) {
      if (kind === "tunisia_standard") {
        setLocalError("Enter the digits before and after the T.");
      } else if (kind === "tunisia_fcr") {
        setLocalError("Enter 1–6 digits for the FCR serial.");
      } else {
        setLocalError("Type the plate text before saving.");
      }
      primaryInputRef.current?.focus();
      return;
    }
    if (kind === "tunisia_standard" && (!left || !right)) {
      setLocalError("Enter at least one digit on each side of the T.");
      return;
    }
    if (kind === "tunisia_fcr" && serial.length > 6) {
      setLocalError("The FCR serial can contain at most six digits.");
      return;
    }
    if (kind === "custom" && (!country.trim() || !plateType.trim())) {
      setAdvanced(true);
      setLocalError("Add the country and plate type for “Other”.");
      return;
    }
    setLocalError(null);
    Keyboard.dismiss();
    onSubmit({
      correctedPlate: composed,
      plateKind: kind,
      customCountry: country.trim(),
      customPlateType: plateType.trim(),
      teamKey: teamKey.trim(),
    });
  };

  const preview = result?.cropped_image ?? photo?.uri ?? null;
  const detected = result?.plate_number?.trim() ?? "";
  const detectedMatches = Boolean(detected) && composed === detected;

  return (
    <Modal visible={visible} animationType="slide" onRequestClose={onClose}>
      <View style={styles.safe}>
        <KeyboardAvoidingView
          style={styles.flex}
          behavior={Platform.OS === "ios" ? "padding" : "height"}
        >
          <View style={styles.header}>
            <Pressable
              onPress={onClose}
              hitSlop={12}
              style={({ pressed }) => [styles.headerButton, pressed && styles.pressed]}
            >
              <Text style={styles.headerButtonText}>Cancel</Text>
            </Pressable>
            <Text style={styles.headerTitle}>Fix the plate</Text>
            <View style={styles.headerButton} />
          </View>

          <ScrollView
            keyboardShouldPersistTaps="handled"
            keyboardDismissMode="interactive"
            contentContainerStyle={styles.content}
          >
            <Text style={styles.label}>PLATE TEXT</Text>

            {kind === "tunisia_standard" ? (
              <View style={styles.plateRow}>
                <TextInput
                  ref={primaryInputRef}
                  value={left}
                  onChangeText={(value) => {
                    setLeft(digitsOnly(value, 3));
                    setLocalError(null);
                  }}
                  selectTextOnFocus
                  keyboardType="number-pad"
                  inputMode="numeric"
                  maxLength={3}
                  placeholder="123"
                  placeholderTextColor="#A7B5B8"
                  style={styles.segment}
                />
                <View style={styles.fixedMark}>
                  <Text style={styles.fixedMarkText}>T</Text>
                </View>
                <TextInput
                  value={right}
                  onChangeText={(value) => {
                    setRight(digitsOnly(value, 4));
                    setLocalError(null);
                  }}
                  selectTextOnFocus
                  keyboardType="number-pad"
                  inputMode="numeric"
                  maxLength={4}
                  placeholder="4567"
                  placeholderTextColor="#A7B5B8"
                  style={[styles.segment, styles.segmentWide]}
                />
              </View>
            ) : kind === "tunisia_fcr" ? (
              <View style={styles.plateRow}>
                <TextInput
                  ref={primaryInputRef}
                  value={serial}
                  onChangeText={(value) => {
                    setSerial(digitsOnly(value, 6));
                    setLocalError(null);
                  }}
                  selectTextOnFocus
                  keyboardType="number-pad"
                  inputMode="numeric"
                  maxLength={6}
                  placeholder="123456"
                  placeholderTextColor="#A7B5B8"
                  style={[styles.segment, styles.segmentWide]}
                />
                <View style={styles.fixedMark}>
                  <Text style={styles.fixedMarkText}>N</Text>
                </View>
              </View>
            ) : (
              <TextInput
                ref={primaryInputRef}
                value={freeText}
                onChangeText={(value) => {
                  setFreeText(value);
                  setLocalError(null);
                }}
                autoCapitalize="characters"
                autoCorrect={false}
                spellCheck={false}
                maxLength={32}
                returnKeyType="done"
                onSubmitEditing={submit}
                placeholder="e.g. AB 1234"
                placeholderTextColor="#A7B5B8"
                style={[styles.freeInput]}
              />
            )}

            <Text style={styles.formatHint}>{HINTS[kind]}</Text>

            {detected && !detectedMatches ? (
              <Pressable
                onPress={useDetected}
                style={({ pressed }) => [styles.suggestion, pressed && styles.pressed]}
              >
                <Text style={styles.suggestionLabel}>DETECTED</Text>
                <Text style={styles.suggestionValue}>{detected}</Text>
                <Text style={styles.suggestionAction}>Use</Text>
              </Pressable>
            ) : null}

            {preview ? (
              <Image source={{ uri: preview }} style={styles.preview} resizeMode="contain" />
            ) : null}

            <Text style={styles.label}>COUNTRY / PLATE TYPE</Text>
            <View style={styles.chips}>
              {KINDS.map((option) => {
                const selected = kind === option.id;
                return (
                  <Pressable
                    key={option.id}
                    onPress={() => selectKind(option.id)}
                    style={[styles.chip, selected && styles.chipSelected]}
                  >
                    <Text style={[styles.chipText, selected && styles.chipTextSelected]}>
                      {option.label}
                    </Text>
                  </Pressable>
                );
              })}
            </View>

            {kind === "custom" && (
              <View style={styles.customBlock}>
                <Text style={styles.subLabel}>COUNTRY</Text>
                <View style={styles.chips}>
                  {COUNTRIES.map((option) => {
                    const selected = country === option;
                    return (
                      <Pressable
                        key={option}
                        onPress={() => setCountry(option)}
                        style={[styles.chip, selected && styles.chipSelected]}
                      >
                        <Text style={[styles.chipText, selected && styles.chipTextSelected]}>
                          {option}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
                <TextInput
                  value={country}
                  onChangeText={setCountry}
                  placeholder="Or enter another country"
                  placeholderTextColor="#93A3A6"
                  autoCapitalize="words"
                  style={styles.input}
                />
                <Text style={styles.subLabel}>PLATE FORMAT</Text>
                <TextInput
                  value={plateType}
                  onChangeText={setPlateType}
                  placeholder="e.g. Standard, European, Temporary"
                  placeholderTextColor="#93A3A6"
                  style={styles.input}
                />
              </View>
            )}

            <Pressable
              onPress={() => setAdvanced((value) => !value)}
              style={({ pressed }) => [styles.advancedToggle, pressed && styles.pressed]}
            >
              <Text style={styles.advancedToggleText}>
                {advanced ? "Hide team options" : "Team options"}
              </Text>
            </Pressable>

            {advanced && (
              <View style={styles.advancedBox}>
                <Text style={styles.advancedLabel}>Feedback key (only if your team requires it)</Text>
                <TextInput
                  value={teamKey}
                  onChangeText={setTeamKey}
                  placeholder="Team key"
                  placeholderTextColor="#93A3A6"
                  secureTextEntry
                  autoCapitalize="none"
                  autoCorrect={false}
                  style={styles.input}
                />
              </View>
            )}

            {(localError || error) && (
              <Text style={styles.error}>{localError ?? error}</Text>
            )}

            <Pressable
              onPress={submit}
              disabled={saving}
              style={({ pressed }) => [
                styles.primary,
                (pressed || saving) && styles.pressed,
              ]}
            >
              {saving ? (
                <ActivityIndicator color="#FFFFFF" />
              ) : (
                <Text style={styles.primaryText}>Save correction</Text>
              )}
            </Pressable>

            <Text style={styles.note}>
              {detectedMatches
                ? "This confirms the scan was correct."
                : "Your correction is stored for review and future training."}
            </Text>
          </ScrollView>
        </KeyboardAvoidingView>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: "#F4F7F8" },
  flex: { flex: 1 },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: "#DCE5E7",
  },
  headerButton: { width: 78, minHeight: 32, justifyContent: "center" },
  headerButtonText: { color: "#0D6570", fontSize: 15, fontWeight: "700" },
  headerTitle: { color: "#102A30", fontSize: 17, fontWeight: "800" },
  content: { padding: 20, paddingBottom: 48, gap: 10 },
  label: { color: "#61757A", fontSize: 12, fontWeight: "800", letterSpacing: 0.7, marginTop: 4 },
  plateRow: { flexDirection: "row", alignItems: "stretch", gap: 10 },
  segment: {
    flex: 1,
    minHeight: 72,
    borderWidth: 1.5,
    borderColor: "#BFDCDD",
    backgroundColor: "#FFFFFF",
    borderRadius: 14,
    paddingHorizontal: 10,
    color: "#102A30",
    fontSize: 30,
    fontWeight: "800",
    letterSpacing: 3,
    textAlign: "center",
  },
  segmentWide: { flex: 1.3 },
  fixedMark: {
    width: 58,
    minHeight: 72,
    borderRadius: 14,
    borderWidth: 1.5,
    borderColor: "#BFDCDD",
    backgroundColor: "#E5F4F2",
    alignItems: "center",
    justifyContent: "center",
  },
  fixedMarkText: { color: "#0D6570", fontSize: 28, fontWeight: "800" },
  freeInput: {
    minHeight: 72,
    borderWidth: 1.5,
    borderColor: "#BFDCDD",
    backgroundColor: "#FFFFFF",
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    color: "#102A30",
    fontSize: 26,
    fontWeight: "800",
    letterSpacing: 2.5,
    textAlign: "center",
  },
  formatHint: { color: "#859498", fontSize: 12, lineHeight: 18, marginTop: -2 },
  suggestion: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    alignSelf: "flex-start",
    paddingVertical: 8,
    paddingHorizontal: 12,
    borderRadius: 12,
    backgroundColor: "#E9F1F1",
  },
  suggestionLabel: { color: "#61757A", fontSize: 10, fontWeight: "800", letterSpacing: 0.8 },
  suggestionValue: { color: "#102A30", fontSize: 14, fontWeight: "800", letterSpacing: 1 },
  suggestionAction: { color: "#0D6570", fontSize: 12, fontWeight: "800" },
  preview: {
    width: "100%",
    height: 96,
    borderRadius: 12,
    backgroundColor: "#E8EFF0",
    marginTop: 2,
  },
  chips: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  chip: {
    borderWidth: 1,
    borderColor: "#DCE5E7",
    backgroundColor: "#FFFFFF",
    borderRadius: 18,
    paddingHorizontal: 13,
    paddingVertical: 9,
  },
  chipSelected: { borderColor: "#0D6570", backgroundColor: "#E5F4F2" },
  chipText: { color: "#61757A", fontSize: 12, fontWeight: "700" },
  chipTextSelected: { color: "#0D6570" },
  row: { flexDirection: "row", gap: 8 },
  rowInput: { flex: 1 },
  input: {
    minHeight: 46,
    borderWidth: 1,
    borderColor: "#DCE5E7",
    backgroundColor: "#FFFFFF",
    borderRadius: 10,
    paddingHorizontal: 12,
    color: "#102A30",
    fontSize: 15,
  },
  advancedToggle: { paddingVertical: 6, alignSelf: "flex-start" },
  advancedToggleText: { color: "#0D6570", fontSize: 13, fontWeight: "700" },
  advancedBox: { gap: 8 },
  advancedLabel: { color: "#61757A", fontSize: 12 },
  primary: {
    minHeight: 54,
    borderRadius: 14,
    backgroundColor: "#0D6570",
    alignItems: "center",
    justifyContent: "center",
    marginTop: 8,
  },
  primaryText: { color: "#FFFFFF", fontSize: 16, fontWeight: "800" },
  pressed: { opacity: 0.7 },
  error: { color: "#962E26", fontSize: 13, lineHeight: 19 },
  note: { color: "#859498", fontSize: 12, lineHeight: 18, textAlign: "center", marginTop: 2 },
  customBlock: { gap: 8, marginTop: 12 },
  subLabel: { color: "#61757A", fontSize: 12, fontWeight: "700", marginTop: 8 },
});
