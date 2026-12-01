// How well automatic outlining agrees with outlines a person has already drawn. Runs the method on
// images marked done and compares; never changes those images.
import { boxIou, boxOf, maskIou } from '../../shared/automask';
import { rasterisePolygons } from '../../shared/automaskModels';
import { useStore } from '../store';
import type { AutoMaskSettings } from '../project/types';
import { ENCODE_SIZE } from '../segment/segmenter';
import { outline, wholePicture } from './runner';

/** Below this box or mask IoU an automatic outline counts as wrong (as in the waspID validation). */
export const FAIL_IOU = 0.8;

export interface CalibrationRow {
  name: string;
  boxIou: number;
  maskIou: number;
  needsReview: boolean;
  reason: string;
  fail: boolean;
}

/** Images a person has finished with at least one polygon: the reference. */
export function calibrationCandidates(): string[] {
  const { images, project } = useStore.getState();
  return images
    .filter((i) => {
      const s = project.images[i.name];
      return s?.status === 'done' && s.annotations > 0 && !s.auto;
    })
    .map((i) => i.name);
}

/** Outline one finished image automatically and compare with the person's outline (null: no polygon to compare with). */
export async function calibrateOne(name: string, settings: AutoMaskSettings): Promise<CalibrationRow | null> {
  const doc = await useStore.getState().readDoc(name);
  const reference = (doc?.annotations ?? []).flatMap((a) => (a.shape.type === 'polygon' && a.shape.points.length >= 3 ? [a.shape.points] : []));
  // An image that started from an automatic outline isn't an independent reference.
  if (!doc || doc.auto || !reference.length) return null;
  const picture = await wholePicture(name);
  const { width, height } = picture;
  const reply = await outline(picture, settings);
  // Compare on the grid the model works at; finer would change the numbers by well under 0.01.
  const scale = Math.min(1, ENCODE_SIZE / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  const ref = rasterisePolygons(reference, w, h, scale);
  const auto = rasterisePolygons(reply.polygon.length ? [reply.polygon] : [], w, h, scale);
  const box = boxIou(boxOf(ref, w, h), boxOf(auto, w, h));
  const mask = maskIou(ref, auto);
  return { name, boxIou: box, maskIou: mask, needsReview: reply.needsReview, reason: reply.reason, fail: box < FAIL_IOU || mask < FAIL_IOU };
}
