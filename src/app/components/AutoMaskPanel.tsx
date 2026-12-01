import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore, DEFAULT_AUTO_SETTINGS, autoEligible } from '../store';
import {
  autoSettings,
  interruptedRun,
  outline,
  pauseAutoMask,
  resetAutoMaskRun,
  spread,
  startAutoMask,
  useAutoMaskRun,
  wholePicture,
} from '../automask/runner';
import type { AutoMaskReply } from '../segment/protocol';
import { Modal } from './Modal';
import { OutlineThumb } from './OutlineThumb';
import { AutoMaskedGrid } from './AutoMaskedGrid';
import { CalibrationDialog } from './CalibrationDialog';

const PREVIEW_COUNT = 20;
const fmt = (n: number) => n.toLocaleString();

function useAutoCounts() {
  const images = useStore((s) => s.images);
  const summaries = useStore((s) => s.project.images);
  return useMemo(() => {
    let candidates = 0, review = 0, auto = 0, reference = 0;
    for (const i of images) {
      const s = summaries[i.name];
      if (autoEligible(s)) candidates++;
      else if (s.status === 'needs-review') review++;
      else if (s.status === 'auto-masked') auto++;
      else if (s.status === 'done' && s.annotations > 0 && !s.auto) reference++;
    }
    return { candidates, review, auto, reference };
  }, [images, summaries]);
}

function etaText(done: number, total: number, startedAt: number) {
  if (done < 3) return '';
  const seconds = ((Date.now() - startedAt) / 1000 / done) * (total - done);
  if (seconds < 90) return ' · about a minute left';
  if (seconds < 3600) return ` · about ${Math.round(seconds / 60)} min left`;
  return ` · about ${(seconds / 3600).toFixed(1)} h left`;
}

/** The "Automatic outlines" section of the side panel. */
export function AutoMaskPanel() {
  const run = useAutoMaskRun();
  const folderName = useStore((s) => s.folder?.name ?? '');
  const counts = useAutoCounts();
  const [dialog, setDialog] = useState<'setup' | 'check' | 'calibrate' | null>(null);
  const { setFilter, goTo } = useStore.getState();
  const busy = run.phase === 'running' || run.phase === 'pausing';
  const canResume = !busy && counts.candidates > 0 && (run.phase === 'paused' || (run.phase === 'idle' && interruptedRun(folderName)));
  // A finished run's numbers belong to the folder it ran in.
  useEffect(() => resetAutoMaskRun(), [folderName]);

  function reviewFlagged() {
    const { images, project } = useStore.getState();
    setFilter('needs-review');
    const first = images.find((i) => project.images[i.name]?.status === 'needs-review');
    if (first) void goTo(first.name);
  }

  return (
    <section className="automask">
      <h2>Automatic outlines</h2>
      {busy ? (
        <>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={run.total} aria-valuenow={run.done}>
            <div className="progress-done" style={{ width: `${(run.done / Math.max(1, run.total)) * 100}%` }} />
          </div>
          <p className="small">
            {run.phase === 'pausing' ? 'Pausing after this image…' : `Outlining ${fmt(run.done)} of ${fmt(run.total)}`}
            <span className="muted">
              {' '}
              · {fmt(run.review)} to review{etaText(run.done, run.total, run.startedAt)}
            </span>
          </p>
          <button onClick={pauseAutoMask} disabled={run.phase === 'pausing'}>
            Pause
          </button>
        </>
      ) : canResume ? (
        <div className="button-row">
          <button className="primary" onClick={() => void startAutoMask()}>
            Resume ({fmt(counts.candidates)} left)
          </button>
          <button onClick={() => setDialog('setup')}>Settings…</button>
        </div>
      ) : (
        <button className="primary" onClick={() => setDialog('setup')} disabled={counts.candidates === 0} title={counts.candidates ? undefined : 'Every image has been outlined or worked on'}>
          Auto-mask {fmt(counts.candidates)} image{counts.candidates === 1 ? '' : 's'}…
        </button>
      )}
      {run.phase === 'finished' && (
        <p className="small ok-text">
          Finished: {fmt(run.accepted)} outlined, {fmt(run.review)} to review{run.passed ? `, ${fmt(run.passed)} left alone` : ''}.
        </p>
      )}
      {run.phase === 'error' && <p className="error small">Stopped: {run.error}</p>}
      {(counts.review > 0 || counts.auto > 0 || counts.reference > 0) && (
        <div className="automask-links">
          {counts.review > 0 && (
            <button onClick={reviewFlagged} title="Show only the images that need checking. Enter accepts, the tools fix an outline, X or Skip rejects the image.">
              Review {fmt(counts.review)} flagged
            </button>
          )}
          {counts.auto > 0 && (
            <button onClick={() => setDialog('check')} title="Glance over the automatic outlines and reject damaged or cut-off objects">
              Check {fmt(counts.auto)} auto-masked…
            </button>
          )}
          {counts.reference > 0 && (
            <button onClick={() => setDialog('calibrate')} title="Compare automatic outlines with images you have already outlined">
              Calibrate…
            </button>
          )}
        </div>
      )}
      {dialog === 'setup' && <AutoMaskDialog candidates={counts.candidates} onClose={() => setDialog(null)} />}
      {dialog === 'check' && <AutoMaskedGrid onClose={() => setDialog(null)} />}
      {dialog === 'calibrate' && <CalibrationDialog onClose={() => setDialog(null)} />}
    </section>
  );
}

interface PreviewTile {
  name: string;
  thumb: ImageBitmap | null;
  width: number;
  height: number;
  reply: AutoMaskReply | null;
  error?: string;
}

function AutoMaskDialog({ candidates, onClose }: { candidates: number; onClose: () => void }) {
  const stored = useStore((s) => s.project.autoMask);
  const classes = useStore((s) => s.project.classes);
  const settings = { ...DEFAULT_AUTO_SETTINGS, ...stored };
  const { updateAutoMaskSettings } = useStore.getState();
  const [tiles, setTiles] = useState<PreviewTile[] | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const cancelled = useRef(false);
  const classValue = settings.classId && classes.some((c) => c.id === settings.classId) ? settings.classId : classes.length === 1 ? classes[0].id : '';

  useEffect(
    () => () => {
      cancelled.current = true;
    },
    [],
  );
  useEffect(() => () => tiles?.forEach((t) => t.thumb?.close()), [tiles]);

  async function tryIt() {
    setPreviewing(true);
    cancelled.current = false;
    const names = spread(useStore.getState().images.map((i) => i.name), PREVIEW_COUNT);
    const current = autoSettings();
    const done: PreviewTile[] = [];
    setTiles([]);
    for (const name of names) {
      if (cancelled.current) break;
      try {
        const picture = await wholePicture(name, 200);
        const reply = await outline(picture, current);
        done.push({ name, thumb: picture.thumb ?? null, width: picture.width, height: picture.height, reply });
      } catch (err) {
        done.push({ name, thumb: null, width: 1, height: 1, reply: null, error: err instanceof Error ? err.message : String(err) });
      }
      if (!cancelled.current) setTiles([...done]);
    }
    if (!cancelled.current) setPreviewing(false);
  }

  const reviewed = tiles?.filter((t) => t.reply?.needsReview || t.error).length ?? 0;

  return (
    <Modal title="Outline images automatically" onClose={onClose} wide={tiles !== null}>
      <p className="small">
        imagoLabel finds the main object in each image and outlines it. Outlines it is sure of are marked <strong>Auto-masked</strong>; the rest are marked{' '}
        <strong>Needs review</strong> for you to check. Images you have already worked on are never changed. It works best with one object per image on a plain background.
      </p>
      <fieldset>
        <legend>Settings</legend>
        <label className="field-row">
          Label the outlines as
          <select value={classValue} onChange={(e) => updateAutoMaskSettings({ classId: e.target.value || null })}>
            <option value="">Unlabelled</option>
            {classes.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <label className="check-row">
          <input type="checkbox" checked={settings.useText} onChange={(e) => updateAutoMaskSettings({ useText: e.target.checked })} />
          Also look for the object by its description
        </label>
        {settings.useText && (
          <label className="stack-row">
            What’s in the images?
            <input value={settings.prompt} onChange={(e) => updateAutoMaskSettings({ prompt: e.target.value })} placeholder="a photo of an insect wing; a transparent wing with veins" />
          </label>
        )}
        {settings.useText && !settings.prompt.trim() && <p className="warn small">Describe the object above, or this setting has no effect.</p>}
        <p className="muted small">
          Optional. Fewer images go to review, especially slide-mounted or pre-cropped ones (on 3,400 insect-wing photos: 11% instead of 21%, with far fewer outlines to redraw).
          But it downloads an extra model once (about 600 MB with a graphics card, 155 MB without) and makes outlining about twice as slow. Separate several descriptions with “;”.
        </p>
      </fieldset>

      {tiles !== null && (
        <>
          <p className="small">
            {previewing ? `Trying ${tiles.length + 1} of ${PREVIEW_COUNT}…` : `${tiles.length - reviewed} of ${tiles.length} would be auto-masked, ${reviewed} sent to review.`}{' '}
            <span className="muted">Nothing is saved.</span>
          </p>
          <div className="thumb-grid">
            {tiles.map((t) => (
              <figure key={t.name} className={`thumb-tile tile-${t.reply?.needsReview || t.error ? 'review' : 'ok'}`} title={t.name}>
                <OutlineThumb bitmap={t.thumb} polygon={t.reply?.polygon ?? []} imageWidth={t.width} imageHeight={t.height} tone={t.reply?.needsReview ? 'review' : 'ok'} />
                <figcaption>{t.error ? `Couldn’t outline: ${t.error}` : t.reply?.needsReview ? t.reply.reason : 'Auto-masked'}</figcaption>
              </figure>
            ))}
          </div>
        </>
      )}

      <div className="modal-actions">
        <button onClick={() => void tryIt()} disabled={previewing}>
          {tiles ? 'Try again' : `Try on ${PREVIEW_COUNT} images`}
        </button>
        <button
          className="primary"
          disabled={candidates === 0 || previewing}
          onClick={() => {
            onClose();
            void startAutoMask();
          }}
        >
          Outline {fmt(candidates)} image{candidates === 1 ? '' : 's'}
        </button>
      </div>
    </Modal>
  );
}
