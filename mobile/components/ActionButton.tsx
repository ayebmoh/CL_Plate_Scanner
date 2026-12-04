import { ActivityIndicator, Pressable, StyleSheet, Text, View } from "react-native";

type Props = {
  title: string;
  onPress: () => void;
  disabled?: boolean;
  loading?: boolean;
  secondary?: boolean;
};

export function ActionButton({ title, onPress, disabled, loading, secondary }: Props) {
  const isDisabled = disabled || loading;
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={isDisabled}
      style={({ pressed }) => [
        styles.button,
        secondary && styles.secondary,
        (pressed || isDisabled) && styles.pressed,
      ]}
    >
      {loading ? (
        <ActivityIndicator color={secondary ? "#0D6570" : "#FFFFFF"} size="small" />
      ) : (
        <Text style={[styles.label, secondary && styles.secondaryLabel]}>{title}</Text>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: {
    minHeight: 56,
    borderRadius: 16,
    backgroundColor: "#0D6570",
    alignItems: "center",
    justifyContent: "center",
    elevation: 2,
    shadowColor: "#000000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.08,
    shadowRadius: 4,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: "rgba(13,101,112,0.12)",
  },
  secondary: {
    backgroundColor: "#FFFFFF",
    borderWidth: 1.5,
    borderColor: "#C9D8DA",
    elevation: 0,
    shadowColor: "transparent",
    shadowOffset: { width: 0, height: 0 },
    shadowOpacity: 0,
    shadowRadius: 0,
  },
  label: { color: "#FFFFFF", fontWeight: "800", fontSize: 16 },
  secondaryLabel: { color: "#0D6570" },
  pressed: { opacity: 0.82 },
});
