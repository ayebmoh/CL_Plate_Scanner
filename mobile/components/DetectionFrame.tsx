import { useEffect, useRef } from "react";
import { Animated, Easing, StyleSheet, View } from "react-native";

import type { Rect } from "../services/plateDetector";

type Props = {
  /**
   * Clear (unshadowed) window in preview pixels. Only rendered when a plate
   * has been detected — while searching nothing is drawn at all.
   */
  target: Rect;
  /** True once a plate has been detected and the border should be shown. */
  active: boolean;
};

const CORNER_COLOR = "rgba(255,255,255,0.95)";
const ANIMATION_MS = 200;
const CORNER_THICKNESS = 4;

/**
 * Detection border: only the four corners of the detected plate are drawn.
 * While searching nothing is rendered — the camera stays clean with no dimming,
 * no guide window, and no border. When a plate is detected the corners glide
 * onto the plate so the user sees exactly where it was found.
 *
 * Position, size and opacity are all JS-driven on the same nodes; never mix a
 * `useNativeDriver: true` animation onto these values.
 */
export function DetectionFrame({ target, active }: Props) {
  const x = useRef(new Animated.Value(target.x)).current;
  const y = useRef(new Animated.Value(target.y)).current;
  const width = useRef(new Animated.Value(target.width)).current;
  const height = useRef(new Animated.Value(target.height)).current;
  const tint = useRef(new Animated.Value(active ? 1 : 0)).current;

  useEffect(() => {
    if (!active) return;
    const animation = Animated.parallel([
      Animated.timing(x, {
        toValue: target.x,
        duration: ANIMATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }),
      Animated.timing(y, {
        toValue: target.y,
        duration: ANIMATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }),
      Animated.timing(width, {
        toValue: target.width,
        duration: ANIMATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }),
      Animated.timing(height, {
        toValue: target.height,
        duration: ANIMATION_MS,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: false,
      }),
    ]);
    animation.start();
    return () => animation.stop();
  }, [height, target.height, target.width, target.x, target.y, width, x, y]);

  useEffect(() => {
    Animated.timing(tint, {
      toValue: active ? 1 : 0,
      duration: 140,
      useNativeDriver: false,
    }).start();
  }, [active, tint]);

  if (!active) return null;

  const cornerSize = Math.max(
    12,
    Math.min(34, Math.round(Math.min(target.width, target.height) * 0.55)),
  );
  const fillOpacity = tint.interpolate({ inputRange: [0, 1], outputRange: [0, 0.06] });

  return (
    <>
      <Animated.View
        pointerEvents="none"
        style={[styles.window, { left: x, top: y, width, height }]}
      >
        <Animated.View
          style={[StyleSheet.absoluteFill, { backgroundColor: "#FFFFFF", opacity: fillOpacity }]}
        />
        <View
          style={[
            styles.corner,
            styles.topLeft,
            { width: cornerSize, height: cornerSize, borderColor: CORNER_COLOR },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.topRight,
            { width: cornerSize, height: cornerSize, borderColor: CORNER_COLOR },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.bottomLeft,
            { width: cornerSize, height: cornerSize, borderColor: CORNER_COLOR },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.bottomRight,
            { width: cornerSize, height: cornerSize, borderColor: CORNER_COLOR },
          ]}
        />
      </Animated.View>
    </>
  );
}

const styles = StyleSheet.create({
  window: {
    position: "absolute",
    overflow: "hidden",
  },
  corner: {
    position: "absolute",
  },
  topLeft: {
    left: 0,
    top: 0,
    borderTopWidth: CORNER_THICKNESS,
    borderLeftWidth: CORNER_THICKNESS,
    borderTopLeftRadius: 5,
  },
  topRight: {
    right: 0,
    top: 0,
    borderTopWidth: CORNER_THICKNESS,
    borderRightWidth: CORNER_THICKNESS,
    borderTopRightRadius: 5,
  },
  bottomLeft: {
    left: 0,
    bottom: 0,
    borderBottomWidth: CORNER_THICKNESS,
    borderLeftWidth: CORNER_THICKNESS,
    borderBottomLeftRadius: 5,
  },
  bottomRight: {
    right: 0,
    bottom: 0,
    borderBottomWidth: CORNER_THICKNESS,
    borderRightWidth: CORNER_THICKNESS,
    borderBottomRightRadius: 5,
  },
});
