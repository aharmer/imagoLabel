// imagoLabel's on-disk format. Everything lives in a hidden `.imagoLabel` folder next to the images:
//
//   .imagoLabel/project.json                 classes, per-image status index, last image
//   .imagoLabel/annotations/<image>.json     annotations for one image
//   .imagoLabel/lock.json                    who has the folder open
//
// All coordinates are in original image pixels, origin top-left.

/**
 * The newest schema this version reads. Files are written as schema 1 unless they use something
 * schema 1 readers would misread: the automatic-outline statuses make them schema 2, which older
 * versions of imagoLabel refuse to open (asking to reload) instead of showing them wrongly.
 */
export const SCHEMA_VERSION = 2;

/**
 * 'auto-masked': outlined automatically and trusted (not checked by a person, so not 'done').
 * 'needs-review': outlined automatically but flagged; held back until a person accepts it.
 */
export type ImageStatus = 'todo' | 'in-progress' | 'done' | 'skipped' | 'auto-masked' | 'needs-review';
export const AUTO_STATUSES: ReadonlySet<ImageStatus> = new Set(['auto-masked', 'needs-review']);

export interface ClassDef {
  id: string;
  name: string;
  color: string;
}

export interface BoxShape {
  type: 'box';
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PolygonShape {
  type: 'polygon';
  /** Closed exterior ring; the last point connects back to the first. */
  points: Array<[number, number]>;
}

export type Shape = BoxShape | PolygonShape;

export interface Annotation {
  id: string;
  /** null until a class is assigned. */
  classId: string | null;
  shape: Shape;
  /** How the shape was made: drawn by hand, segmented from clicks, or outlined automatically. */
  source: 'manual' | 'sam' | 'auto';
  score?: number;
  createdAt: string;
  updatedAt: string;
}

/** What automatic outlining made of an image. Kept after the image is reviewed, as a record. */
export interface AutoInfo {
  /** 'hybrid' (classical + SAM + background prompt) or 'hybrid+text' (with OWLv2 detection). */
  method: string;
  needsReview: boolean;
  /** Machine-readable reasons, e.g. ["edge:LT", "low_score"]. */
  flags: string[];
  /** The same in plain language ('' when nothing is wrong). */
  reason: string;
  /** SAM's confidence in the outline, 0–1. */
  score: number;
  /** Two independent outlines agreed closely. */
  confirmed: boolean;
  at: string;
}

export interface ImageDoc {
  app: 'imagoLabel';
  schema: number;
  image: { name: string; width: number; height: number };
  status: ImageStatus;
  annotations: Annotation[];
  auto?: AutoInfo;
  updatedAt: string;
}

export interface ImageSummary {
  status: ImageStatus;
  annotations: number;
  /** Why it needs review (only for 'needs-review'). */
  reason?: string;
  /** It has been outlined automatically (so automatic outlining won't touch it again). */
  auto?: boolean;
  updatedAt: string;
}

/** Project settings for automatic outlining. */
export interface AutoMaskSettings {
  /** What's in the images, for text detection, e.g. "an insect wing". */
  prompt: string;
  /** Use text detection (OWLv2, a larger download) as well as the background model. */
  useText: boolean;
  /** Class given to automatic outlines (null = unlabelled). */
  classId: string | null;
}

export interface ProjectFile {
  app: 'imagoLabel';
  schema: number;
  classes: ClassDef[];
  /** Status of every image that has been touched; untouched images are 'todo'. */
  images: Record<string, ImageSummary>;
  lastImage: string | null;
  autoMask?: AutoMaskSettings;
  createdAt: string;
  updatedAt: string;
}

export const STATUS_LABEL: Record<ImageStatus, string> = {
  todo: 'To do',
  'in-progress': 'In progress',
  done: 'Done',
  skipped: 'Skipped',
  'auto-masked': 'Auto-masked',
  'needs-review': 'Needs review',
};

/** The schema a project file needs: 2 once it holds automatic-outline statuses. */
export const projectSchema = (project: ProjectFile) => (Object.values(project.images).some((i) => AUTO_STATUSES.has(i.status)) ? 2 : 1);
/** The schema an image file needs. */
export const docSchema = (doc: ImageDoc) => (AUTO_STATUSES.has(doc.status) || doc.auto || doc.annotations.some((a) => a.source === 'auto') ? 2 : 1);

export function newProject(): ProjectFile {
  const now = new Date().toISOString();
  return { app: 'imagoLabel', schema: 1, classes: [], images: {}, lastImage: null, createdAt: now, updatedAt: now };
}

export function newImageDoc(name: string, width: number, height: number): ImageDoc {
  return {
    app: 'imagoLabel',
    schema: 1,
    image: { name, width, height },
    status: 'todo',
    annotations: [],
    updatedAt: new Date().toISOString(),
  };
}

export const newId = () => crypto.randomUUID();

export function shapeBounds(shape: Shape): BoxShape {
  if (shape.type === 'box') return shape;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of shape.points) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return { type: 'box', x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

/** Well-separated colours for the first classes. */
const PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#469990', '#dcbeff', '#9a6324', '#800000', '#aaffc3', '#808000', '#000075'];

function hslHex(hue: number, saturation: number, lightness: number) {
  const s = saturation / 100;
  const l = lightness / 100;
  const k = (n: number) => (n + hue / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const channel = (n: number) => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))));
  return `#${[0, 8, 4].map((n) => channel(n).toString(16).padStart(2, '0')).join('')}`;
}

/** The colour for the n-th class: the palette, then hues spread by the golden angle so long lists stay varied. */
export function classColor(n: number) {
  if (n < PALETTE.length) return PALETTE[n];
  return hslHex((n * 137.508) % 360, 65, n % 2 ? 42 : 55);
}
export const nextClassColor = (existing: ClassDef[]) => classColor(existing.length);
