// Automatic outlining of a whole folder: which images to do, running through them in the
// background (pausable, and resumable after a reload because every result is saved as it comes),
// and one-off runs that save nothing (the 20-image preview and the calibration check).
import { create } from 'zustand';
import { ENCODE_SIZE, segmenter } from '../segment/segmenter';
import type { AutoMaskReply } from '../segment/protocol';
import { autoEligible, DEFAULT_AUTO_SETTINGS, useStore } from '../store';
import { newId, type Annotation, type AutoMaskSettings } from '../project/types';

export type RunPhase = 'idle' | 'running' | 'pausing' | 'paused' | 'finished' | 'error';

interface RunState {
  phase: RunPhase;
  done: number;
  total: number;
  accepted: number;
  review: number;
  /** Images left alone: a person worked on them meanwhile, or they couldn't be read. */
  passed: number;
  error: string | null;
  startedAt: number;
}

export const useAutoMaskRun = create<RunState>(() => ({ phase: 'idle', done: 0, total: 0, accepted: 0, review: 0, passed: 0, error: null, startedAt: 0 }));
const setRun = (patch: Partial<RunState>) => useAutoMaskRun.setState(patch);

/** Save at least this often during a run, so a reload loses little. */
const FLUSH_MS = 4000;
const RUN_KEY = (folder: string) => `imagoLabel-automask:${folder}`;

/** A run was going on in this folder when the page was closed or reloaded. */
export function interruptedRun(folder: string) {
  try {
    return localStorage.getItem(RUN_KEY(folder)) !== null;
  } catch {
    return false;
  }
}

function markRun(folder: string, active: boolean) {
  try {
    if (active) localStorage.setItem(RUN_KEY(folder), new Date().toISOString());
    else localStorage.removeItem(RUN_KEY(folder));
  } catch {
    // Only used to offer "resume" after a reload.
  }
}

/** Images automatic outlining would fill: untouched, or opened but left empty, and never outlined automatically. */
export function autoCandidates(): string[] {
  const { images, project } = useStore.getState();
  return images.filter((i) => autoEligible(project.images[i.name])).map((i) => i.name);
}

export function autoSettings(): AutoMaskSettings {
  return { ...DEFAULT_AUTO_SETTINGS, ...useStore.getState().project.autoMask };
}

/** Text prompts from the "What's in the images?" setting (several can be separated by ;). */
export function promptsFrom(settings: AutoMaskSettings): string[] | null {
  if (!settings.useText) return null;
  const prompts = settings.prompt.split(/[;\n]/).map((p) => p.trim()).filter(Boolean);
  return prompts.length ? prompts : null;
}

export interface WholePicture {
  bitmap: ImageBitmap;
  width: number;
  height: number;
}

/** An image scaled so its long side is what the model works at; `thumb` also returns a small copy. */
export async function wholePicture(name: string, thumb = 0): Promise<WholePicture & { thumb?: ImageBitmap }> {
  const entry = useStore.getState().images.find((i) => i.name === name);
  if (!entry) throw new Error(`No image named ${name}`);
  const full = await createImageBitmap(await entry.handle.getFile(), { imageOrientation: 'from-image' });
  const { width, height } = full;
  const scale = ENCODE_SIZE / Math.max(width, height);
  try {
    const bitmap = await createImageBitmap(full, { resizeWidth: Math.max(1, Math.round(width * scale)), resizeHeight: Math.max(1, Math.round(height * scale)), resizeQuality: 'high' });
    const small = thumb ? await createImageBitmap(bitmap, { resizeWidth: thumb, resizeQuality: 'medium' }) : undefined;
    return { bitmap, width, height, thumb: small };
  } finally {
    full.close();
  }
}

/** Outline one image without saving anything. */
export function outline(picture: WholePicture, settings: AutoMaskSettings): Promise<AutoMaskReply> {
  return segmenter.autoMask(() => Promise.resolve(picture.bitmap), picture.width, picture.height, { prompts: promptsFrom(settings) });
}

/** The class automatic outlines get: the chosen one, or the only one there is. */
function outlineClass(settings: AutoMaskSettings) {
  const { classes } = useStore.getState().project;
  if (settings.classId && classes.some((c) => c.id === settings.classId)) return settings.classId;
  return classes.length === 1 ? classes[0].id : null;
}

export function pauseAutoMask() {
  if (useAutoMaskRun.getState().phase === 'running') setRun({ phase: 'pausing' });
}

/** Outline every candidate image, saving each result as it comes. */
export async function startAutoMask() {
  const run = useAutoMaskRun.getState();
  if (run.phase === 'running' || run.phase === 'pausing') return;
  const store = useStore.getState();
  const folder = store.folder;
  if (!folder) return;
  const names = autoCandidates();
  const settings = autoSettings();
  const classId = outlineClass(settings);
  setRun({ phase: 'running', done: 0, total: names.length, accepted: 0, review: 0, passed: 0, error: null, startedAt: Date.now() });
  markRun(folder.name, true);

  let lastFlush = performance.now();
  const load = (i: number) => {
    const pending = i < names.length ? wholePicture(names[i]) : null;
    pending?.catch(() => undefined);
    return pending;
  };
  let next = load(0);
  let stopped: 'paused' | 'closed' | 'error' | null = null;
  for (let i = 0; i < names.length; i++) {
    if (useAutoMaskRun.getState().phase === 'pausing') {
      stopped = 'paused';
      break;
    }
    if (useStore.getState().folder !== folder) {
      stopped = 'closed';
      break;
    }
    const name = names[i];
    let picture: WholePicture;
    try {
      picture = await next!;
    } catch {
      setRun({ done: i + 1, passed: useAutoMaskRun.getState().passed + 1 });
      next = load(i + 1);
      continue;
    }
    // Read the next image while this one is being outlined.
    next = load(i + 1);
    try {
      const reply = await outline(picture, settings);
      const time = new Date().toISOString();
      const annotations: Annotation[] = reply.polygon.length
        ? [{ id: newId(), classId, shape: { type: 'polygon', points: reply.polygon }, source: 'auto', score: reply.score, createdAt: time, updatedAt: time }]
        : [];
      const saved = await useStore.getState().saveAutoResult(name, {
        width: picture.width,
        height: picture.height,
        status: reply.needsReview ? 'needs-review' : 'auto-masked',
        annotations,
        auto: { method: reply.method, needsReview: reply.needsReview, flags: reply.flags, reason: reply.reason, score: reply.score, confirmed: reply.confirmed, at: time },
      });
      const s = useAutoMaskRun.getState();
      setRun({
        done: i + 1,
        accepted: s.accepted + (saved && !reply.needsReview ? 1 : 0),
        review: s.review + (saved && reply.needsReview ? 1 : 0),
        passed: s.passed + (saved ? 0 : 1),
      });
    } catch (err) {
      picture.bitmap.close();
      setRun({ error: err instanceof Error ? err.message : String(err) });
      stopped = 'error';
      break;
    }
    if (performance.now() - lastFlush > FLUSH_MS) {
      lastFlush = performance.now();
      void useStore.getState().flushSaves();
    }
  }
  next?.then((p) => p.bitmap.close()).catch(() => undefined);
  await useStore.getState().flushSaves();
  if (stopped === 'closed') {
    setRun({ phase: 'idle' });
    return;
  }
  if (stopped !== 'paused') markRun(folder.name, false);
  setRun({ phase: stopped === 'paused' ? 'paused' : stopped === 'error' ? 'error' : 'finished' });
}

/** Forget a finished or paused run's numbers (e.g. when another folder is opened). */
export function resetAutoMaskRun() {
  const { phase } = useAutoMaskRun.getState();
  if (phase !== 'running' && phase !== 'pausing') setRun({ phase: 'idle', done: 0, total: 0, accepted: 0, review: 0, passed: 0, error: null });
}

/** Evenly spread picks from a list, so a sample covers every part of a folder (and every imager in it). */
export function spread<T>(items: T[], count: number): T[] {
  if (items.length <= count) return items;
  return Array.from({ length: count }, (_, i) => items[Math.floor(((i + 0.5) * items.length) / count)]);
}
