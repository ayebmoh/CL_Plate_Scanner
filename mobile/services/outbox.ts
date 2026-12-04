import * as LegacyFS from "expo-file-system/legacy";

import type { PlateFeedback } from "./api";
import type { SelectedPhoto } from "../types/scan";

const ROOT = LegacyFS.documentDirectory ? `${LegacyFS.documentDirectory}plate-outbox/` : null;

async function ensureDir(path: string) {
  if (!ROOT) return;
  const info = await LegacyFS.getInfoAsync(path);
  if (!info.exists) await LegacyFS.makeDirectoryAsync(path, { intermediates: true });
}

export async function queueScan(photo: SelectedPhoto): Promise<boolean> {
  if (!ROOT) return false;
  const dir = `${ROOT}scans/`;
  await ensureDir(dir);
  const id = `scan-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const copiedUri = `${dir}${id}.jpg`;
  await LegacyFS.copyAsync({ from: photo.uri, to: copiedUri });
  await LegacyFS.writeAsStringAsync(
    `${dir}${id}.json`,
    JSON.stringify({ photo: { ...photo, uri: copiedUri } }),
  );
  return true;
}

export async function queueFeedback(photo: SelectedPhoto, feedback: PlateFeedback): Promise<boolean> {
  if (!ROOT) return false;
  const dir = `${ROOT}feedback/`;
  await ensureDir(dir);
  const id = `feedback-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const copiedUri = `${dir}${id}.jpg`;
  await LegacyFS.copyAsync({ from: photo.uri, to: copiedUri });
  await LegacyFS.writeAsStringAsync(
    `${dir}${id}.json`,
    JSON.stringify({ photo: { ...photo, uri: copiedUri }, feedback }),
  );
  return true;
}

export async function flushScanOutbox(
  retry: (photo: SelectedPhoto) => Promise<unknown>,
): Promise<number> {
  if (!ROOT) return 0;
  const dir = `${ROOT}scans/`;
  await ensureDir(dir);
  const names = await LegacyFS.readDirectoryAsync(dir);
  let sent = 0;
  for (const name of names) {
    if (!name.endsWith(".json")) continue;
    const jsonUri = `${dir}${name}`;
    try {
      const record = JSON.parse(await LegacyFS.readAsStringAsync(jsonUri));
      await retry(record.photo as SelectedPhoto);
      await LegacyFS.deleteAsync(jsonUri, { idempotent: true });
      await LegacyFS.deleteAsync((record.photo as SelectedPhoto).uri, { idempotent: true });
      sent += 1;
    } catch {
      // Keep this item in the outbox until the server and network are ready.
    }
  }
  return sent;
}

export async function flushFeedbackOutbox(
  retry: (photo: SelectedPhoto, feedback: PlateFeedback) => Promise<unknown>,
): Promise<number> {
  if (!ROOT) return 0;
  const dir = `${ROOT}feedback/`;
  await ensureDir(dir);
  const names = await LegacyFS.readDirectoryAsync(dir);
  let sent = 0;
  for (const name of names) {
    if (!name.endsWith(".json")) continue;
    const jsonUri = `${dir}${name}`;
    try {
      const record = JSON.parse(await LegacyFS.readAsStringAsync(jsonUri));
      await retry(record.photo as SelectedPhoto, record.feedback as PlateFeedback);
      await LegacyFS.deleteAsync(jsonUri, { idempotent: true });
      await LegacyFS.deleteAsync((record.photo as SelectedPhoto).uri, { idempotent: true });
      sent += 1;
    } catch {
      // Keep this item in the outbox until the server and network are ready.
    }
  }
  return sent;
}
