// The model side of automatic outlining: asking SAM 2.1 for box and background masks, and running
// OWLv2 text-prompted detection. Shared by the app's segmentation worker and the Node validation
// harness (scripts/automask), so both run the same code against the same model files.
import { Tensor } from '@huggingface/transformers';
import { candidateMasks, simplifyRing, traceOuterContour, upsampleMask } from './mask';
import { boxIou, type Box, type Detections, type Picture, type SamMask, type SamRunner } from './automask';

export const SAM_REPO = 'onnx-community/sam2.1-hiera-small-ONNX';
export const SAM_DTYPES = {
  gpu: { vision_encoder: 'fp16', prompt_encoder_mask_decoder: 'fp32' },
  cpu: { vision_encoder: 'q8', prompt_encoder_mask_decoder: 'q8' },
} as const;

export const OWL_REPO = 'Xenova/owlv2-base-patch16-ensemble';
/** The fp16 export gives wrong boxes on WebGPU, so the GPU runs fp32; the CPU runs the 8-bit one. */
export const OWL_DTYPES = { gpu: 'fp32', cpu: 'q8' } as const;
const OWL_SIZE = 960;
const OWL_MEAN = [0.48145466, 0.4578275, 0.40821073];
const OWL_STD = [0.26862954, 0.26130258, 0.27577711];

/**
 * SAM prompts against one encoded picture. SAM 2's decoder offers three readings of each prompt;
 * masklib.py asks for a single mask, which SAM 2 picks from the same three by its own score
 * (unless its extra single-mask reading is very stable), so take the best-scoring one.
 */
// Transformers.js model and processor types are too loose to be useful here.
export function samRunner(model: any, processor: any, embeddings: Record<string, Tensor>, inputs: any, width: number, height: number): SamRunner {
  const ip = processor.image_processor;
  const pad = ip.do_pad && ip.pad_size ? ip.pad_size : null;
  const run = async (prompt: Record<string, Tensor>): Promise<SamMask> => {
    const outputs = await model({ ...embeddings, ...prompt });
    const candidates = candidateMasks(outputs, inputs.reshaped_input_sizes[0], pad);
    const best = candidates.reduce((a, c) => (c.score > a.score ? c : a));
    return { mask: upsampleMask(best, width, height), score: best.score };
  };
  return {
    box: (b: Box) =>
      run({ input_boxes: processor.reshape_input_points([[[b[0], b[1], b[2], b[3]]]], inputs.original_sizes, inputs.reshaped_input_sizes, true) }),
    background: () => {
      const dx = width * 0.015;
      const dy = height * 0.015;
      const points = [[dx, dy], [width - dx, dy], [dx, height - dy], [width - dx, height - dy], [width / 2, height / 2]];
      return run({
        input_points: processor.reshape_input_points([[points]], inputs.original_sizes, inputs.reshaped_input_sizes),
        input_labels: new Tensor('int64', BigInt64Array.from([1n, 1n, 1n, 1n, 0n]), [1, 1, 5]),
      });
    },
  };
}

/**
 * OWLv2's input as the Python processor makes it: the picture padded to a square (bottom/right,
 * mid-grey), resized to 960 px, normalised. Transformers.js stretches instead, which moves boxes.
 */
export function owlPixelValues(pic: Picture): Tensor {
  const { data, width: W, height: H, channels: C } = pic;
  const side = Math.max(W, H);
  const scale = side / OWL_SIZE;
  const out = new Float32Array(3 * OWL_SIZE * OWL_SIZE);
  const plane = OWL_SIZE * OWL_SIZE;
  // Bilinear sampling of the padded square (pixel centres aligned), grey outside the picture.
  for (let y = 0; y < OWL_SIZE; y++) {
    const sy = (y + 0.5) * scale - 0.5;
    const y0 = Math.floor(sy);
    const wy = sy - y0;
    for (let x = 0; x < OWL_SIZE; x++) {
      const sx = (x + 0.5) * scale - 0.5;
      const x0 = Math.floor(sx);
      const wx = sx - x0;
      for (let c = 0; c < 3; c++) {
        const at = (xx: number, yy: number) => {
          if (xx >= W || yy >= H) return 127.5;
          return data[(Math.max(0, yy) * W + Math.max(0, xx)) * C + c];
        };
        const v = (at(x0, y0) * (1 - wx) + at(x0 + 1, y0) * wx) * (1 - wy) + (at(x0, y0 + 1) * (1 - wx) + at(x0 + 1, y0 + 1) * wx) * wy;
        out[c * plane + y * OWL_SIZE + x] = (v / 255 - OWL_MEAN[c]) / OWL_STD[c];
      }
    }
  }
  return new Tensor('float32', out, [1, 3, OWL_SIZE, OWL_SIZE]);
}

/** Tokenised prompts, padded as OWLv2 expects; compute once per prompt list. */
export function owlTextInputs(tokenizer: any, prompts: string[]) {
  return tokenizer(prompts, { padding: 'max_length', truncation: true });
}

/** Boxes after non-maximum suppression, best first, clipped to the picture (as masklib.py's Owl.candidates). */
export async function owlDetect(model: any, textInputs: any, pic: Picture, top = 50, nmsIou = 0.3): Promise<Detections> {
  const out = await model({ ...textInputs, pixel_values: owlPixelValues(pic) });
  const logits = out.logits.data as Float32Array;
  const boxes = out.pred_boxes.data as Float32Array;
  const [, count, queries] = out.logits.dims as number[];
  const side = Math.max(pic.width, pic.height);
  const all: Array<{ box: Box; score: number }> = [];
  for (let k = 0; k < count; k++) {
    let best = -Infinity;
    for (let q = 0; q < queries; q++) best = Math.max(best, logits[k * queries + q]);
    const [cx, cy, w, h] = boxes.subarray(k * 4, k * 4 + 4);
    all.push({ box: [(cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side], score: 1 / (1 + Math.exp(-best)) });
  }
  all.sort((a, b) => b.score - a.score);
  const kept: typeof all = [];
  for (const cand of all.slice(0, top)) if (kept.every((k) => boxIou(k.box, cand.box) <= nmsIou)) kept.push(cand);
  return {
    boxes: kept.map(({ box: b }): Box => [Math.max(0, b[0]), Math.max(0, b[1]), Math.min(pic.width, b[2]), Math.min(pic.height, b[3])]),
    scores: kept.map((k) => k.score),
  };
}

/** Polygon tolerance in picture pixels, as for clicked outlines. */
const SIMPLIFY_TOLERANCE = 1;

/** The outline of a mask on the picture's grid as a polygon in original-image pixels. */
export function maskToPolygon(mask: Uint8Array, width: number, height: number, imageWidth: number, imageHeight: number): Array<[number, number]> {
  const sx = width / imageWidth;
  const sy = height / imageHeight;
  const round = (v: number) => Math.round(v * 100) / 100;
  return simplifyRing(traceOuterContour(mask, width, height), SIMPLIFY_TOLERANCE).map(([x, y]): [number, number] => [round((x + 0.5) / sx), round((y + 0.5) / sy)]);
}

/** Fill polygons (even-odd, pixel centres) into a width×height mask, coordinates scaled by `scale`. */
export function rasterisePolygons(polygons: Array<Array<[number, number]>>, width: number, height: number, scale = 1): Uint8Array {
  const mask = new Uint8Array(width * height);
  for (const poly of polygons) {
    if (poly.length < 3) continue;
    const one = new Uint8Array(width * height);
    const pts = poly.map(([x, y]) => [x * scale, y * scale]);
    let minY = Infinity, maxY = -Infinity;
    for (const [, y] of pts) {
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    const crossings: number[] = [];
    for (let row = Math.max(0, Math.floor(minY)); row <= Math.min(height - 1, Math.ceil(maxY)); row++) {
      const cy = row + 0.5;
      crossings.length = 0;
      for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const [xi, yi] = pts[i];
        const [xj, yj] = pts[j];
        if (yi > cy !== yj > cy) crossings.push(xi + ((cy - yi) / (yj - yi)) * (xj - xi));
      }
      crossings.sort((a, b) => a - b);
      for (let k = 0; k + 1 < crossings.length; k += 2) {
        const from = Math.max(0, Math.ceil(crossings[k] - 0.5));
        const to = Math.min(width - 1, Math.floor(crossings[k + 1] - 0.5));
        for (let x = from; x <= to; x++) one[row * width + x] ^= 1;
      }
    }
    for (let i = 0; i < mask.length; i++) mask[i] |= one[i];
  }
  return mask;
}
