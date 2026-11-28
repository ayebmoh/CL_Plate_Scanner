import { ActivityIndicator, Pressable, StyleSheet, Text } from "react-native";

type Props = { title: string; onPress: () => void; disabled?: boolean; loading?: boolean; secondary?: boolean };

export function ActionButton({ title, onPress, disabled, loading, secondary }: Props) {
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={disabled || loading}
      style={({ pressed }) => [styles.button, secondary && styles.secondary, (pressed || disabled || loading) && styles.dimmed]}
    >
      {loading ? <ActivityIndicator color={secondary ? "#0D6570" : "#FFFFFF"} /> : <Text style={[styles.label, secondary && styles.secondaryLabel]}>{title}</Text>}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: { minHeight: 52, borderRadius: 14, backgroundColor: "#0D6570", alignItems: "center", justifyContent: "center", paddingHorizontal: 18 },
  secondary: { backgroundColor: "#E9F2F2", borderWidth: 1, borderColor: "#D0E2E3" },
  label: { color: "#FFFFFF", fontWeight: "700", fontSize: 16 },
  secondaryLabel: { color: "#0D6570" },
  dimmed: { opacity: 0.58 },
});
