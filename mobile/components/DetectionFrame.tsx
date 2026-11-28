import { useEffect, useRef } from "react";
import { Animated, Easing, StyleSheet, View } from "react-native";

import type { Rect } from "../services/plateDetector";

type Props = {
  /**
   * Clear (unshadowed) window in preview pixels. While searching this is the
   * fixed guide; once the backend confirms a plate it is that plate's box.
   */
  target: Rect;
  /** True only after the backend confirmed the plate and its exact box. */
  locked: boolean;
};

const SHADOW_COLOR = "rgba(3,7,9,0.6)";
// Neutral on purpose: the reticle never changes hue, so a plate is never
// signalled with a colour that could be read as a different state.
const GUIDE_COLOR = "rgba(128,128,128,0.82)"; // Changed to gray
const LOCKED_COLOR = "rgba(128,128,128,0.98)"; // Changed to gray
const ANIMATION_MS = 200;
const CORNER_THICKNESS = 6; // Thicker border

/**
 * QR-scanner style viewfinder: the camera is dimmed everywhere except a clear
 * window, and only the four corners of that window are drawn. While searching,
 * the window stays fixed as a guide. The window only moves onto a plate after
 * the backend returned the exact plate box, which is the only time a detection
 * is drawn — so the reticle can never sit on the wrong part of the frame.
 *
 * There is deliberately no sweep, pulse, counter or label here. Position, size
 * and opacity are all JS-driven on the same nodes; never mix a
 * `useNativeDriver: true` animation onto these values.
 */
export function DetectionFrame({ target, locked }: Props) {
  const x = useRef(new Animated.Value(target.x)).current;
  const y = useRef(new Animated.Value(target.y)).current;
  const width = useRef(new Animated.Value(target.width)).current;
  const height = useRef(new Animated.Value(target.height)).current;
  const tint = useRef(new Animated.Value(locked ? 1 : 0)).current;

  useEffect(() => {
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
      toValue: locked ? 1 : 0,
      duration: 160,
      useNativeDriver: false,
    }).start();
  }, [locked, tint]);

  const cornerSize = Math.max(
    12,
    Math.min(34, Math.round(Math.min(target.width, target.height) * 0.55)),
  );
  const cornerColor = locked ? LOCKED_COLOR : GUIDE_COLOR;
  const fillOpacity = tint.interpolate({ inputRange: [0, 1], outputRange: [0, 0.0] }); // Changed to 0.0 to make it transparent

  return (
    <>
      {/* Four panes dim everything outside the clear window. */}
      <Animated.View pointerEvents="none" style={[styles.pane, { left: 0, right: 0, top: 0, height: y }]} />
      <Animated.View
        pointerEvents="none"
        style={[styles.pane, { left: 0, right: 0, top: Animated.add(y, height), bottom: 0 }]}
      />
      <Animated.View
        pointerEvents="none"
        style={[styles.pane, { left: 0, top: y, width: x, height }]}
      />
      <Animated.View
        pointerEvents="none"
        style={[styles.pane, { left: Animated.add(x, width), right: 0, top: y, height }]}
      />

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
            { width: cornerSize, height: cornerSize, borderColor: cornerColor },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.topRight,
            { width: cornerSize, height: cornerSize, borderColor: cornerColor },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.bottomLeft,
            { width: cornerSize, height: cornerSize, borderColor: cornerColor },
          ]}
        />
        <View
          style={[
            styles.corner,
            styles.bottomRight,
            { width: cornerSize, height: cornerSize, borderColor: cornerColor },
          ]}
        />
      </Animated.View>
    </>
  );
}

const styles = StyleSheet.create({
  pane: {
    position: "absolute",
    backgroundColor: SHADOW_COLOR,
  },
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
