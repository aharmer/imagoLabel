import { useEffect, useRef, useState } from 'react';
import { useStore } from '../store';
import { autoSettings, spread } from '../automask/runner';
import { FAIL_IOU, calibrateOne, calibrationCandidates, type CalibrationRow } from '../automask/calibrate';
import { Modal } from './Modal';

const median = (xs: number[]) => {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const f3 = (v: number) => (Number.isNaN(v) ? '–' : v.toFixed(3));
const pct = (a: number, b: number) => (b ? `${Math.round((a / b) * 100)}%` : '–');

/**
 * Runs automatic outlining on images a person has already outlined and marked done, without
 * changing them, and reports how often it agrees: the check to make before trusting auto-masked
 * images in a new kind of image set.
 */
export function CalibrationDialog({ onClose }: { onClose: () => void }) {
  const [available] = useState(() => calibrationCandidates());
  const [size, setSize] = useState(() => Math.min(200, available.length));
  const [rows, setRows] = useState<CalibrationRow[]>([]);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stop = useRef(false);
  const { goTo } = useStore.getState();

  useEffect(
    () => () => {
      stop.current = true;
    },
    [],
  );

  async function start() {
    stop.current = false;
    setError(null);
    const names = spread(available, size);
    const settings = autoSettings();
    const found: CalibrationRow[] = [];
    setRows([]);
    setProgress({ done: 0, total: names.length });
    for (let i = 0; i < names.length && !stop.current; i++) {
      try {
        const row = await calibrateOne(names[i], settings);
        if (row) found.push(row);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
        break;
      }
      if (stop.current) break;
      setRows([...found]);
      setProgress({ done: i + 1, total: names.length });
    }
    setProgress((p) => (p ? { ...p, total: p.done } : p));
  }

  const running = progress !== null && progress.done < progress.total && !error;
  const accepted = rows.filter((r) => !r.needsReview);
  const review = rows.filter((r) => r.needsReview);
  const fails = rows.filter((r) => r.fail).sort((a, b) => Number(a.needsReview) - Number(b.needsReview) || a.maskIou - b.maskIou);
  const acceptedFails = accepted.filter((r) => r.fail).length;

  return (
    <Modal title="Calibrate automatic outlines" onClose={onClose} wide={rows.length > 0}>
      <p className="small">
        Outlines images you have already finished, without changing them, and compares the result with your outlines. An automatic outline counts as wrong when its box or its
        area overlaps yours by less than {Math.round(FAIL_IOU * 100)}% (intersection over union). What matters most: <strong>how many auto-accepted outlines are wrong</strong>{' '}
        (should be about none) and how many images go to review (your checking work).
      </p>
      {available.length === 0 ? (
        <p className="muted">No finished images with outlines to compare with. Outline a few dozen images by hand, covering each kind of picture, and mark them done.</p>
      ) : (
        <label className="field-row">
          Images to check
          <select value={size} onChange={(e) => setSize(Number(e.target.value))} disabled={running}>
            {[50, 200, 500].filter((n) => n < available.length).map((n) => (
              <option key={n} value={n}>
                {n} (spread through the folder)
              </option>
            ))}
            <option value={available.length}>All {available.length.toLocaleString()} finished images</option>
          </select>
        </label>
      )}

      {progress && (
        <p className="small">
          {running ? `Checking ${progress.done} of ${progress.total}…` : `Checked ${rows.length} images.`}
          {error && <span className="error"> Stopped: {error}</span>}
        </p>
      )}

      {rows.length > 0 && (
        <>
          <table className="calibration">
            <thead>
              <tr>
                <th />
                <th>Images</th>
                <th>Wrong</th>
                <th>Median area overlap</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Auto-accepted</th>
                <td>
                  {accepted.length} ({pct(accepted.length, rows.length)})
                </td>
                <td className={acceptedFails ? 'error' : 'ok-text'}>{acceptedFails}</td>
                <td>{f3(median(accepted.map((r) => r.maskIou)))}</td>
              </tr>
              <tr>
                <th>Sent to review</th>
                <td>
                  {review.length} ({pct(review.length, rows.length)})
                </td>
                <td>{review.filter((r) => r.fail).length}</td>
                <td>{f3(median(review.map((r) => r.maskIou)))}</td>
              </tr>
            </tbody>
          </table>
          {!running && (
            <p className="small">
              {acceptedFails === 0
                ? `No auto-accepted outline was wrong in this sample: on images like these, auto-masked outlines can be trusted (still glance over them for damaged or cut-off objects).`
                : `${acceptedFails} auto-accepted outline${acceptedFails === 1 ? ' was' : 's were'} wrong. Look at ${acceptedFails === 1 ? 'it' : 'them'} below before relying on auto-masked images.`}
            </p>
          )}
          {fails.length > 0 && (
            <>
              <h3 className="small">Wrong outlines (double-click to open)</h3>
              <ul className="calibration-fails">
                {fails.map((r) => (
                  <li
                    key={r.name}
                    onDoubleClick={() => {
                      onClose();
                      void goTo(r.name);
                    }}
                  >
                    <span className={r.needsReview ? 'muted' : 'error'}>{r.needsReview ? 'review' : 'accepted'}</span>
                    <span className="image-name">{r.name}</span>
                    <span className="muted">
                      box {f3(r.boxIou)} · area {f3(r.maskIou)}
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      )}

      <div className="modal-actions">
        {running ? (
          <button onClick={() => (stop.current = true)}>Stop</button>
        ) : (
          <button className="primary" onClick={() => void start()} disabled={available.length === 0}>
            {rows.length ? 'Check again' : 'Start'}
          </button>
        )}
      </div>
    </Modal>
  );
}
