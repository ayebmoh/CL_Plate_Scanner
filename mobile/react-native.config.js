// Expo's autolinker does not recognize onnxruntime-react-native's legacy
// unimodule.json as a React Native Android module. Supplying an explicit root
// lets Expo inspect and link its native Android sources.
module.exports = {
  dependencies: {
    'onnxruntime-react-native': {
      root: './node_modules/onnxruntime-react-native',
    },
  },
};
