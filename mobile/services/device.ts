import { File, Paths } from "expo-file-system";

const DEVICE_FILE = new File(Paths.document, "plate-scanner-device-id.txt");
let cached: string | null = null;

function createId(): string {
  const random = Math.random().toString(36).slice(2, 10);
  return `dev_${Date.now().toString(36)}${random}`;
}

/**
 * Stable, anonymous installation id. It lets the backend count independent
 * agreements on the same correction without collecting any personal data.
 */
export function getDeviceId(): string {
  if (cached) return cached;
  try {
    if (DEVICE_FILE.exists) {
      const saved = DEVICE_FILE.textSync().trim();
      if (saved) {
        cached = saved;
        return saved;
      }
    }
    const created = createId();
    DEVICE_FILE.writeSync(created);
    cached = created;
    return created;
  } catch {
    cached = createId();
    return cached;
  }
}
