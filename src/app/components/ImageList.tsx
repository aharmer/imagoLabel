import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import { useStore, type Filter } from '../store';
import { STATUS_LABEL, type ImageStatus } from '../project/types';

const ROW_HEIGHT = 30;
/** Rows also show why an image needs review when that's what is listed. */
const REVIEW_ROW_HEIGHT = 46;
const OVERSCAN = 10;
const STATUSES: ImageStatus[] = ['todo', 'in-progress', 'needs-review', 'auto-masked', 'done', 'skipped'];

export function ImageList() {
  const images = useStore((s) => s.images);
  const summaries = useStore((s) => s.project.images);
  const currentName = useStore((s) => s.currentName);
  const filter = useStore((s) => s.filter);
  const setFilter = useStore((s) => s.setFilter);
  const goTo = useStore((s) => s.goTo);

  const classes = useStore((s) => s.project.classes);
  const activeClassId = useStore((s) => s.activeClassId);

  // Several images can be selected (Ctrl/Shift-click, Select all) to label their outlines at once.
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [anchor, setAnchor] = useState<string | null>(null);
  const [labelClass, setLabelClass] = useState<string>('');
  const [labelling, setLabelling] = useState<{ done: number; total: number } | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const scrollRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [height, setHeight] = useState(600);

  const counts = useMemo(() => {
    const c: Record<ImageStatus, number> = { todo: 0, 'in-progress': 0, done: 0, skipped: 0, 'auto-masked': 0, 'needs-review': 0 };
    for (const image of images) c[summaries[image.name]?.status ?? 'todo']++;
    return c;
  }, [images, summaries]);

  const visible = useMemo(
    () => (filter === 'all' ? images : images.filter((i) => (summaries[i.name]?.status ?? 'todo') === filter)),
    [images, summaries, filter],
  );

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setHeight(el.clientHeight));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const rowHeight = filter === 'needs-review' ? REVIEW_ROW_HEIGHT : ROW_HEIGHT;

  // A selection only ever covers images that are listed.
  useEffect(() => {
    setSelected(new Set());
    setAnchor(null);
  }, [filter, images]);

  const chosenClass = classes.some((c) => c.id === labelClass) || labelClass === 'none' ? labelClass : (activeClassId ?? classes[0]?.id ?? '');

  function changeSelection(next: ReadonlySet<string>) {
    setSelected(next);
    setMessage(null);
  }

  function clickRow(event: MouseEvent, name: string) {
    if (labelling) return;
    if (event.shiftKey) {
      const from = visible.findIndex((i) => i.name === (anchor ?? currentName));
      const to = visible.findIndex((i) => i.name === name);
      const [a, b] = from < 0 ? [to, to] : [Math.min(from, to), Math.max(from, to)];
      changeSelection(new Set(visible.slice(a, b + 1).map((i) => i.name)));
      return;
    }
    if (event.ctrlKey || event.metaKey) {
      const next = new Set(selected);
      // The image on screen counts as selected when a selection starts from it.
      if (next.size === 0 && currentName && currentName !== name && visible.some((i) => i.name === currentName)) next.add(currentName);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      changeSelection(next);
      setAnchor(name);
      return;
    }
    if (selected.size) changeSelection(new Set());
    setAnchor(name);
    void goTo(name);
  }

  const selectAll = () => changeSelection(new Set(visible.map((i) => i.name)));

  async function applyClass() {
    const classId = chosenClass === 'none' ? null : chosenClass;
    const names = visible.filter((i) => selected.has(i.name)).map((i) => i.name);
    setLabelling({ done: 0, total: names.length });
    try {
      const { outlines, empty } = await useStore.getState().labelImages(names, classId, (done) => setLabelling({ done, total: names.length }));
      const className = classes.find((c) => c.id === classId)?.name;
      const what = className ? `as ${className}` : 'as unlabelled';
      const none = empty ? ` ${empty.toLocaleString()} of the images have no outlines.` : '';
      setSelected(new Set());
      setMessage(outlines ? `Labelled ${outlines.toLocaleString()} outline${outlines === 1 ? '' : 's'} ${what}.${none}` : `Nothing to change: the outlines were already labelled ${what}.${none}`);
    } catch (err) {
      setMessage(`Couldn’t label the images: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLabelling(null);
    }
  }

  // Keep the current image in view when navigating with the keyboard.
  useEffect(() => {
    const el = scrollRef.current;
    const index = visible.findIndex((i) => i.name === currentName);
    if (!el || index < 0) return;
    const top = index * rowHeight;
    if (top < el.scrollTop) el.scrollTop = top;
    else if (top + rowHeight > el.scrollTop + el.clientHeight) el.scrollTop = top + rowHeight - el.clientHeight;
  }, [currentName, visible, rowHeight]);

  const first = Math.max(0, Math.floor(scrollTop / rowHeight) - OVERSCAN);
  const last = Math.min(visible.length, Math.ceil((scrollTop + height) / rowHeight) + OVERSCAN);
  const done = counts.done + counts.skipped;

  return (
    <aside className="panel image-list">
      <div className="panel-head">
        <div className="progress-label">
          <strong>{done}</strong> of {images.length} finished
        </div>
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={images.length} aria-valuenow={done}>
          <div className="progress-done" style={{ width: `${(counts.done / images.length) * 100}%` }} />
          <div className="progress-skipped" style={{ width: `${(counts.skipped / images.length) * 100}%` }} />
          <div className="progress-auto" style={{ width: `${(counts['auto-masked'] / images.length) * 100}%` }} />
          <div className="progress-started" style={{ width: `${(counts['in-progress'] / images.length) * 100}%` }} />
          <div className="progress-review" style={{ width: `${(counts['needs-review'] / images.length) * 100}%` }} />
        </div>
        {counts['auto-masked'] + counts['needs-review'] > 0 && (
          <div className="progress-label muted small">
            {counts['auto-masked']} auto-masked · {counts['needs-review']} need review
          </div>
        )}
        <div className="filter-row">
          <select value={filter} onChange={(e) => setFilter(e.target.value as Filter)} aria-label="Show images">
            <option value="all">All images ({images.length})</option>
            {STATUSES.map((s) => (
              <option key={s} value={s}>
                {STATUS_LABEL[s]} ({counts[s]})
              </option>
            ))}
          </select>
          <button
            onClick={selectAll}
            disabled={!visible.length || Boolean(labelling)}
            title="Select every image listed, e.g. to give all their outlines a class. Ctrl-click or Shift-click images to select some of them."
          >
            Select all
          </button>
        </div>
        {selected.size > 0 && (
          <div className="selection-bar">
            <div className="selection-top">
              <strong>{selected.size.toLocaleString()} selected</strong>
              <button onClick={() => changeSelection(new Set())} disabled={Boolean(labelling)}>
                Clear
              </button>
            </div>
            {classes.length === 0 ? (
              <p className="muted small">Add a class in the right-hand panel to label these images’ outlines.</p>
            ) : (
              <div className="selection-label">
                <select value={chosenClass} onChange={(e) => setLabelClass(e.target.value)} aria-label="Class to give their outlines" disabled={Boolean(labelling)}>
                  {classes.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                  <option value="none">No class</option>
                </select>
                <button
                  className="primary"
                  onClick={() => void applyClass()}
                  disabled={Boolean(labelling)}
                  title="Give every outline in the selected images this class. Their status does not change."
                >
                  {labelling ? `Labelling ${labelling.done.toLocaleString()} of ${labelling.total.toLocaleString()}…` : 'Label outlines'}
                </button>
              </div>
            )}
          </div>
        )}
        {message && (
          <p className="small ok-text" role="status">
            {message}
          </p>
        )}
      </div>
      <div ref={scrollRef} className="image-scroll" onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}>
        <div style={{ height: visible.length * rowHeight, position: 'relative' }}>
          {visible.slice(first, last).map((image, i) => {
            const summary = summaries[image.name];
            const status = summary?.status ?? 'todo';
            const label = STATUS_LABEL[status] ?? status;
            const showReason = filter === 'needs-review' && summary?.reason;
            return (
              <button
                key={image.name}
                className={`image-row${image.name === currentName ? ' current' : ''}${selected.has(image.name) ? ' selected' : ''}${showReason ? ' with-reason' : ''}`}
                style={{ top: (first + i) * rowHeight, height: rowHeight }}
                aria-pressed={selected.size > 0 ? selected.has(image.name) : undefined}
                // Shift-click would otherwise select the text of the rows in between.
                onMouseDown={(e) => {
                  if (e.shiftKey) e.preventDefault();
                }}
                onClick={(e) => clickRow(e, image.name)}
                title={`${image.name} · ${label}${summary?.reason ? ` · ${summary.reason}` : ''}`}
              >
                <span className={`status-dot ${status}`} aria-label={label} />
                <span className="image-text">
                  <span className="image-name">{image.name}</span>
                  {showReason && <span className="image-reason">{summary.reason}</span>}
                </span>
                {summary && summary.annotations > 0 && <span className="count">{summary.annotations}</span>}
              </button>
            );
          })}
        </div>
        {visible.length === 0 && <p className="muted small pad">No images with this status.</p>}
      </div>
    </aside>
  );
}
