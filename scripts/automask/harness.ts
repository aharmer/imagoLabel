// Runs imagoLabel's automatic outlining on a folder of images from Node, with the same code
// (src/shared/automask*.ts) and the same model files and precisions as the browser, and writes the
// results in the layout of the specimen-masking skill's segment.py, so its score.py can compare
// them with reference outlines:
//
//   <out>/segmentation.csv     one row per image (status, needs_review, flags, ...)
//   <out>/masks/<stem>.png     the outline as a mask on the original pixel grid
//   <out>/polygons.jsonl       the outline polygons, in original pixels
//
// It only reads the image folder. Build and run (see README, "Validating automatic outlines"):
//   npm run harness -- --images <folder> --out <folder> [--owl] [--device webgpu|cpu] [--files list.txt] [--limit N]
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, extname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { AutoModel, AutoProcessor, AutoTokenizer, Owlv2ForObjectDetection, RawImage, env, type Tensor } from '@huggingface/transformers';
import sharp from 'sharp';
import { AUTO_MASK_DEFAULTS, autoSegment, rasterisePolygons, resizeArea, reviewReason, type Box, type Picture } from '../../src/shared/automask';
import { OWL_DTYPES, OWL_REPO, SAM_DTYPES, SAM_REPO, maskToPolygon, owlDetect, owlTextInputs, samRunner } from '../../src/shared/automaskModels';

const { values: args } = parseArgs({
  options: {
    images: { type: 'string' },
    out: { type: 'string' },
    owl: { type: 'boolean', default: false },
    prompts: { type: 'string', default: 'a photo of an insect wing|a transparent insect wing with veins' },
    device: { type: 'string', default: 'webgpu' },
    files: { type: 'string' },
    limit: { type: 'string' },
    cache: { type: 'string', default: join(homedir(), '.cache', 'imagolabel-models') },
  },
});
if (!args.images || !args.out) {
  console.error('usage: --images <folder> --out <folder> [--owl] [--prompts "a|b"] [--device webgpu|cpu] [--files list.txt] [--limit N]');
  process.exit(1);
}
const ENCODE_SIZE = 1024; // as the app (segmenter.ts)
const gpu = args.device === 'webgpu';
env.cacheDir = args.cache!;

const out = args.out;
mkdirSync(join(out, 'masks'), { recursive: true });
const csvPath = join(out, 'segmentation.csv');
const COLUMNS = ['file', 'status', 'needs_review', 'flags', 'reason', 'confirmed', 'bg_agree', 'bg_score', 'good_bg', 'x0', 'y0', 'x1', 'y1', 'area_frac', 'main_frac', 'sam_score', 'agreement', 'owl_score', 'n_objects', 'classical_box', 'owl_box', 'seconds'];
const done = new Set<string>();
if (existsSync(csvPath)) {
  for (const line of readFileSync(csvPath, 'utf8').split('\n').slice(1)) if (line) done.add(line.split(',')[0]);
} else {
  writeFileSync(csvPath, COLUMNS.join(',') + '\n');
}

let files = readdirSync(args.images).filter((f) => /\.(jpe?g|png|webp|bmp)$/i.test(f)).sort();
if (args.files) {
  const wanted = new Set(readFileSync(args.files, 'utf8').split(/\r?\n/).map((s) => s.trim()).filter(Boolean));
  files = files.filter((f) => wanted.has(f));
}
if (args.limit) files = files.slice(0, Number(args.limit));
const todo = files.filter((f) => !done.has(f));
console.log(`${files.length} images, ${done.size} already done, ${todo.length} to run; device ${args.device}, ${args.owl ? 'with' : 'without'} OWLv2`);

// Transformers.js model and processor types are too loose to be useful here.
const processor: any = await AutoProcessor.from_pretrained(SAM_REPO);
const model: any = await AutoModel.from_pretrained(SAM_REPO, {
  device: { vision_encoder: gpu ? 'webgpu' : 'cpu', prompt_encoder_mask_decoder: 'cpu' },
  dtype: gpu ? SAM_DTYPES.gpu : SAM_DTYPES.cpu,
});
let owl: { model: any; text: any } | null = null;
if (args.owl) {
  const tokenizer = await AutoTokenizer.from_pretrained(OWL_REPO);
  const owlModel = await Owlv2ForObjectDetection.from_pretrained(OWL_REPO, { device: gpu ? 'webgpu' : 'cpu', dtype: gpu ? OWL_DTYPES.gpu : OWL_DTYPES.cpu });
  owl = { model: owlModel, text: owlTextInputs(tokenizer, args.prompts!.split('|')) };
}

const fmtBox = (b: Box | null, s: number) => (b ? `"${b.map((v) => (v / s).toFixed(0)).join(',')}"` : '');
const num = (v: number | null | undefined) => (v === null || v === undefined || Number.isNaN(v) ? '' : String(v));

let n = 0;
const started = performance.now();
for (const file of todo) {
  const t0 = performance.now();
  const raw = await RawImage.read(join(args.images, file));
  const { width: W, height: H } = raw;
  const scale = ENCODE_SIZE / Math.max(W, H);
  const pw = Math.max(1, Math.round(W * scale));
  const ph = Math.max(1, Math.round(H * scale));
  const pic: Picture = { data: resizeArea({ data: raw.data, width: W, height: H, channels: raw.channels }, pw, ph), width: pw, height: ph, channels: 3 };

  const inputs = await processor(new RawImage(pic.data as Uint8Array, pw, ph, 3));
  const embeddings: Record<string, Tensor> = await model.get_image_embeddings(inputs);
  const detections = owl ? await owlDetect(owl.model, owl.text, pic) : null;
  const r = await autoSegment(pic, samRunner(model, processor, embeddings, inputs, pw, ph), detections, AUTO_MASK_DEFAULTS, pw / W);
  for (const t of Object.values(embeddings)) t.dispose?.();

  const polygon = r.mask ? maskToPolygon(r.mask, pw, ph, W, H) : [];
  const full = rasterisePolygons(polygon.length >= 3 ? [polygon] : [], W, H);
  const png = Buffer.alloc(W * H);
  for (let i = 0; i < full.length; i++) png[i] = full[i] ? 255 : 0;
  await sharp(png, { raw: { width: W, height: H, channels: 1 } }).toColourspace('b-w').png({ compressionLevel: 6 }).toFile(join(out, 'masks', `${basename(file, extname(file))}.png`));
  appendFileSync(join(out, 'polygons.jsonl'), JSON.stringify({ file, width: W, height: H, polygon, needsReview: r.needsReview, flags: r.flags, reason: reviewReason(r) }) + '\n');

  const sx = pw / W;
  let area = 0;
  for (let i = 0; i < full.length; i++) area += full[i];
  const ys: number[] = [];
  const xs: number[] = [];
  for (const [x, y] of polygon) {
    xs.push(x);
    ys.push(y);
  }
  const row = [
    file,
    r.status,
    r.needsReview ? 'True' : 'False',
    r.flags.join(';'),
    `"${reviewReason(r)}"`,
    r.confirmed ? 'True' : 'False',
    num(r.bgAgree),
    num(r.bgScore),
    r.goodBg ? 'True' : 'False',
    xs.length ? Math.min(...xs).toFixed(1) : '',
    ys.length ? Math.min(...ys).toFixed(1) : '',
    xs.length ? Math.max(...xs).toFixed(1) : '',
    ys.length ? Math.max(...ys).toFixed(1) : '',
    num(area / (W * H)),
    num(r.mainFrac),
    num(r.score),
    num(r.agreement),
    num(r.owlScore),
    String(r.objects),
    fmtBox(r.classicalBox, sx),
    fmtBox(r.owlBox, sx),
    ((performance.now() - t0) / 1000).toFixed(3),
  ];
  appendFileSync(csvPath, row.join(',') + '\n');
  n++;
  if (n % 25 === 0 || n === todo.length) {
    const rate = (performance.now() - started) / 1000 / n;
    console.log(`${n}/${todo.length}  ${rate.toFixed(2)} s/image  ~${((rate * (todo.length - n)) / 60).toFixed(0)} min left`);
  }
}
