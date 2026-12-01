# imagoLabel

**Free, browser-based image annotation with one-click segmentation, for training deep learning models.**

🌐 **https://imago-label.vercel.app**

imagoLabel runs entirely in your browser: open a folder of images, click an object to segment it, assign a class, and export annotations in common training formats (COCO, YOLO, Pascal VOC). Images never leave your computer, and there is nothing to install.

> **Status:** ready to use. Open a folder, click objects to outline them automatically (or draw boxes and polygons by hand), and export for training.

## Roadmap

| Phase | Scope |
|---|---|
| 0. Model benchmark ✓ | Measure candidate SAM models on CPU and GPU across the team's machines |
| 1. Core ✓ | Open a folder, image list, zoom/pan, manual boxes and polygons, classes, autosave, per-image status and resume |
| 2. One-click segmentation ✓ | SAM in a background worker, include/exclude points, background pre-encoding, segment-the-visible-area when zoomed |
| **3. Export and import** ✓ | COCO, YOLO (detect and seg), Pascal VOC, CSV; import COCO/YOLO |
| **4. Polish** ✓ | Undo/redo, shortcuts, dark mode, offline support, public release |
| **5. Automatic outlines** | Auto-mask a whole folder, review only the flagged images, calibrate against your own outlines |

## Using imagoLabel

1. Open **https://imago-label.vercel.app** in Chrome, Edge or Brave (Brave needs a one-time setting; the app shows how).
2. Click **Open image folder…** and choose a folder of JPEG, PNG or WebP images.
3. Add your classes on the right, pick the **Segment** tool (S) and click an object. The first time, the segmentation model (about 100 MB) downloads and is then cached by the browser.

**Many classes?** Click **Add classes from a list…** under the classes and choose a CSV or text file with one class name per line (only the first column is read; a heading such as "class" or "species" is recognised and can be skipped). imagoLabel shows which names are new before adding them, and leaves out names that are already classes or appear twice.

Annotations save automatically into a hidden `.imagoLabel` folder inside the image folder, so you can close the tab and carry on later; imagoLabel reopens at the image you were on. If the folder is open somewhere else (another tab, or a colleague on a shared drive), imagoLabel warns you before opening it.

| Key | Action |
|---|---|
| S / V / B / P | Segment, Select, Box, Polygon tool |
| ? | Show every shortcut |
| 1–9 | Use that class (and apply it to the selected shape) |
| Enter | Mark image done and go to the next (or finish a polygon) |
| X | Skip (reject) the image and go to the next |
| ← / → | Previous / next image |
| Delete | Delete the selected shape |
| Ctrl+Z / Ctrl+Shift+Z | Undo / redo |
| Scroll · Space+drag | Zoom · pan (with Select, drag empty space to pan) |
| F | Fit image to window |
| Alt+click a polygon point | Remove that point |
| Ctrl+click · Shift+click in the image list | Select several images, to give all their outlines a class |

**Segmenting:** click an object and imagoLabel outlines it; drag a box instead for thin or awkward objects. To fix an outline, **click a part it missed** (a leg, an antenna) to add it, or **right-click** an area to remove it; **Backspace** undoes your last click. Clicking well away from the outline keeps it and starts the next object, so most objects are a single click. **Enter** keeps the outline without starting another, and **Esc** discards it. Zoom in on small objects before clicking: imagoLabel then segments just the visible area, which gives much sharper outlines.

**Labelling many images at once:** select images in the list with **Ctrl+click** (one at a time) or **Shift+click** (a range), or click **Select all** to take every image listed (pick a status in the filter above it first, e.g. Auto-masked). Choose a class in the bar that appears and click **Label outlines**: every outline in those images gets that class, and their status doesn't change.

Segmentation uses [SAM 2.1 small](https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX), running on your graphics card when it can and on the CPU otherwise. Upcoming images are prepared in the background so clicks are near-instant.

**Large images.** Images are displayed from a copy no larger than 4096 px, so they open quickly. Zoom in past that and imagoLabel fetches the visible part at full resolution from the original file, and hands the model the same full-resolution crop, so outlines on small details are as sharp as the photo allows.

**Working offline.** After the first visit the app keeps itself in the browser's cache, and the segmentation model is cached too, so imagoLabel keeps working with no network — handy in a collection room or on a laptop away from the desk. It can also be installed as a desktop app from the browser's address bar. When a new version is published, a prompt appears offering to reload.

**Brave users:** Brave turns off the folder access imagoLabel relies on. Open `brave://flags/#file-system-access-api`, set it to **Enabled**, and relaunch.

## Automatic outlines (Auto-mask)

For folders with **one main object per image on a fairly plain background** (specimens, wings, leaves, seeds, slide mounts), imagoLabel can outline every image for you and send only the doubtful ones to you to check.

1. In the right-hand panel, under **Automatic outlines**, click **Auto-mask N images…**. Choose the class the outlines get, and click **Try on 20 images** to see what it makes of a spread of your images (nothing is saved).
2. Click **Outline N images**. It works through every image you haven't worked on yet, in the background: carry on annotating meanwhile, **Pause** at any time, and after closing the tab click **Resume**. Images you have already outlined, finished or skipped are never changed.
3. Each image ends up **Auto-masked** (the outline is trusted) or **Needs review** (with the reason, e.g. "The object touches the edge of the picture").
4. Click **Review N flagged**: the list shows only those images, with the reason under each name. **Enter** accepts the outline (Done), the usual tools fix it first if needed, and **X** (or Skip) rejects the image.
5. Click **Check N auto-masked…** and glance over the thumbnails. The automatic method can't tell that a specimen is **damaged or cut off by the frame**, so click any such image to reject it (it becomes Skipped); **Mark the rest done** accepts the rest of the page.

If the outlines came out without the class you wanted, filter the list to **Auto-masked** (or Needs review), click **Select all**, choose the class and click **Label outlines**.

**How it decides.** Two independent outlines are made with SAM 2.1: one from a box around whatever differs from a smooth background fitted to the picture's border, and one by asking SAM for the background (points in the four corners) and taking everything else. When they agree closely and nothing looks odd, the outline is trusted. Images are flagged when the object touches the frame, seems to be more than one object, comes out in pieces, is unusually large or small, or the model is unsure. An optional setting, **Also look for the object by its description** ("What's in the images?", e.g. "a photo of an insect wing"), adds text-prompted detection with [OWLv2](https://huggingface.co/Xenova/owlv2-base-patch16-ensemble); it sends fewer images to review (on waspID 11% instead of 21%) and leaves far fewer outlines to redraw, mainly on slide-mounted and pre-cropped pictures, but it is a large extra download (about 600 MB with a graphics card, 155 MB without) and about twice as slow. The method is a port of the pipeline validated on waspID; the numbers are under **Validating automatic outlines** in the Development section.

**Calibrate before trusting it on a new kind of image.** **Calibrate…** runs the method on images you have already outlined and marked done, without changing them, and reports how often it agrees with you: how many auto-accepted outlines were wrong (box or area overlap below 80%), and how many images went to review. Outline a few dozen images by hand covering each camera or setup first if you have none.

**In the files.** Automatic outlines have `"source": "auto"`; the image file records what the method made of it (`"auto": {"method", "needsReview", "flags", "reason", "score", "confirmed", "at"}`), and `project.json` lists the reason for each image needing review. Files using the new statuses are written as schema 2, which older versions of imagoLabel refuse to open (asking you to reload) rather than misreading. Other tools that only treat `"done"` as finished stay safe: neither new status is `"done"`.

**Export.** "Every annotated image" includes auto-masked images; "Only images marked done" includes only those a person accepted. Images that need review are always left out.

**Speed.** About 0.6 s per image with a graphics card (measured on an RTX A4000; about twice that with text detection) and about 8 s per image without one (measured in Chrome on the CPU), so a folder of 3,000 images takes about half an hour with a graphics card and several hours without. A click on the current image only waits for the image being outlined at that moment.

## Exporting for training

**Export…** in the right-hand panel creates a named dataset folder inside a folder you choose, so exports sit side by side instead of mixing together:

| Format | What you get |
|---|---|
| **YOLO — boxes** (Ultralytics detect) | `labels/train/*.txt` with one box per line, plus `data.yaml` |
| **YOLO — polygons** (Ultralytics segment) | The same, with a polygon per line |
| **YOLO — classification** (Ultralytics classify) | `train/<class>/image.jpg` folders, from cropped annotations or whole single-class images |
| **COCO JSON** | One `annotations.json` with boxes and polygons |
| **Pascal VOC XML** | One `.xml` per image, boxes only |
| **CSV** | One row per annotation, with the polygon when there is one |

Options: copy the images alongside the labels (so the export is ready to train on), set your own train/validation/test split with two sliders, and choose whether to export every annotated image (automatic outlines included) or only those marked done. Skipped images, images that need review, and annotations without a class are left out.

The split is decided by hashing each file name, so an image always lands in the same set: annotating more images and re-exporting won't move existing images between training, validation and test. With a small dataset the actual proportions can differ a little from the percentages you ask for; the export summary reports what each set actually got.

For **classification**, each annotation is cropped out and saved in a folder named after its class, so one photo holding a specimen and a label yields one training image for each. Alternatively, whole images can be sorted by class, in which case images holding more than one class are left out and reported.

For YOLO the generated `data.yaml` deliberately omits `path`, so Ultralytics resolves `train:`/`val:` relative to the file itself:

```bash
yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640
```

Classification datasets have no data.yaml at all: Ultralytics takes the class names from the folder names. Train them from the export folder:

```bash
yolo classify train data=. model=yolo11n-cls.pt epochs=100 imgsz=224
```

**Import…** reads annotations made elsewhere — a COCO JSON file, or a folder of YOLO label files (with `data.yaml` or `classes.txt` for the class names). Annotations are matched to images by file name, existing classes are reused, and you choose whether images that already have annotations are replaced.

## Segmentation benchmark

The benchmark page times one-click segmentation models in your browser on your hardware:

- **Encode:** the heavy step, run once per image.
- **Click:** the time from a click to a mask, run on every click.

Please run it on the computers you'd annotate on, then send the copied results back.

1. Open **https://imago-label.vercel.app/bench/** in **Chrome or Microsoft Edge**.
2. Give the machine a name, and optionally choose one of your own typical images.
3. Click **Run benchmark**. The first run downloads the models (a few hundred MB in total), and later runs use the browser's cache.
4. Click **Copy results** and paste them into an email, Teams message or GitHub issue.

**Candidate models:** [SlimSAM-77](https://huggingface.co/Xenova/slimsam-77-uniform), [SAM 2.1 tiny/small](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX) and the [SAM 3 tracker](https://huggingface.co/onnx-community/sam3-tracker-ONNX). They run via [Transformers.js](https://github.com/huggingface/transformers.js) and ONNX Runtime Web: on the CPU (WebAssembly) or on the GPU (WebGPU, including integrated graphics). On GPU runs, only the image encoder uses the GPU; the small mask decoder always runs on the CPU.

## Development

Requires [Node.js](https://nodejs.org/) 24 LTS or newer.

```bash
npm install
npm run dev          # http://localhost:5173 (benchmark at /bench/)
npm run build        # production build in dist/
npm run typecheck
```

Multi-threaded CPU inference needs the page to be *cross-origin isolated*. The dev server and `vercel.json` both send the required `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers. ONNX Runtime's WebAssembly files are copied into `public/ort/` by `scripts/copy-ort.mjs` and served from imagoLabel's own origin rather than a CDN.

**Tech stack:** Vite, React, TypeScript, Transformers.js / ONNX Runtime Web. Deployed as a static site.

### Validating automatic outlines

The automatic-outline logic lives in `src/shared/automask.ts` (no model code) and `src/shared/automaskModels.ts` (SAM and OWLv2 calls), shared by the app's worker and a Node harness. The harness runs the same code on a folder with the same model files and precisions as the browser (WebGPU fp16 SAM encoder through ONNX Runtime's Node WebGPU backend, or `--device cpu` for the browser's 8-bit CPU build). It only reads the folder, and writes results in the layout of the specimen-masking pipeline's `segment.py`, so its `score.py` can compare them with reference outlines:

```bash
npm run harness -- --images <image folder> --out <results folder> [--owl] [--device webgpu|cpu] [--files list.txt] [--limit N]
python score.py --seg <results folder> --ref-imagolabel <image folder>/.imagoLabel/annotations
```

It is resumable (images already in `<results>/segmentation.csv` are skipped).

**Results on waspID** (3,473 photos of New Zealand Hymenoptera forewings from 8 imagers, scored against 3,435 hand outlines; a *wrong* outline has box or mask IoU below 0.8):

| Method | Auto-accepted | Wrong among them | Sent to review | Wrong outlines in review | Median mask IoU |
|---|---|---|---|---|---|
| Python reference pipeline (PyTorch, full precision) | 2,960 | 0 | 13.8% | 47 | 0.991 |
| imagoLabel, default (no text detection), GPU | 2,705 | 1¹ | 21.3% | 319 | 0.986 |
| imagoLabel, with text detection (OWLv2), GPU | 3,053 | 0 | 11.1% | 84 | 0.988 |
| imagoLabel, default, CPU (8-bit), 685 images stratified by imager | 571 | 0 | 15.0% | 55 | 0.989 |

¹ Mask IoU 0.94 with box IoU 0.79: the outlines differ in where the wing's base ends, not a bad mask.

Share sent to review per imager, default / with text detection: Darren Ward (1,883 images, many pre-cropped) 25% / 15%; Liam Kendall (430, slide mounts with bubbles) 46% / 21%; Junlin Cao 13% / 6%; Chloe Loomes 7% / 0%; Maddy Pye 5% / 1%; Aaron Harmer 3% / 0%; Jasmine Gunton 1% / 0%; Yitong Xia 0% / 0%.

Notes: the browser build's outlines match the Node harness's (median IoU 0.996 on a 58-image spot check, same flags on 57). The Python pipeline's own acceptance rule needs OWLv2 boxes to agree; without them it sent 71% of images to review, so imagoLabel also trusts an unflagged outline that matches the independent background outline (mask IoU ≥ 0.88, `bgAgreeIou`). That rule added no wrong auto-accepted outlines in either mode. Text detection mainly saves redrawing on slide-mounted and pre-cropped images; it is off by default because of its download size and speed (median 1.2 s vs 0.6 s per image on an RTX A4000; 2.2 s on the CPU without it).

> **Working inside Dropbox/OneDrive?** Exclude `node_modules` and `dist` from syncing. On Windows with Dropbox, run this in PowerShell from the repo folder (create the folders first if needed):
> `Set-Content -Path node_modules -Stream com.dropbox.ignored -Value 1`

## Licence

[MIT](LICENSE). The segmentation models have their own licences (SlimSAM, SAM 2.1 and OWLv2: Apache 2.0; SAM 3: see Meta's SAM 3 model card). Check them before redistributing model weights.
