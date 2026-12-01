import { useEffect, useState } from 'react';
import { useStore } from '../store';
import { Modal } from './Modal';
import { OutlineThumb } from './OutlineThumb';

const PAGE_SIZE = 40;
const THUMB = 200;

interface Tile {
  bitmap: ImageBitmap | null;
  polygon: Array<[number, number]>;
  width: number;
  height: number;
}

/**
 * Every auto-masked image as a thumbnail with its outline. The automatic method can't tell that an
 * object is damaged or cut off by the frame, so a person glances over these: one click rejects an
 * image (it becomes Skipped, so it is left out of exports); a second click takes that back.
 */
export function AutoMaskedGrid({ onClose }: { onClose: () => void }) {
  // Fixed when the dialog opens, so rejected images stay in place and can be clicked back.
  const [names] = useState(() => {
    const { images, project } = useStore.getState();
    return images.filter((i) => project.images[i.name]?.status === 'auto-masked').map((i) => i.name);
  });
  const summaries = useStore((s) => s.project.images);
  const [page, setPage] = useState(0);
  const [tiles, setTiles] = useState<Record<string, Tile>>({});
  const pages = Math.max(1, Math.ceil(names.length / PAGE_SIZE));
  const onPage = names.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const { setImageStatus, goTo } = useStore.getState();

  useEffect(() => {
    let cancelled = false;
    const loaded: Tile[] = [];
    (async () => {
      for (const name of onPage) {
        const { images, readDoc } = useStore.getState();
        const entry = images.find((i) => i.name === name);
        if (!entry || cancelled) continue;
        try {
          const [doc, bitmap] = await Promise.all([
            readDoc(name),
            entry.handle.getFile().then((f) => createImageBitmap(f, { resizeWidth: THUMB, resizeQuality: 'medium', imageOrientation: 'from-image' })),
          ]);
          const shape = doc?.annotations.find((a) => a.shape.type === 'polygon')?.shape;
          const tile = { bitmap, polygon: shape?.type === 'polygon' ? shape.points : [], width: doc?.image.width ?? bitmap.width, height: doc?.image.height ?? bitmap.height };
          if (cancelled) {
            bitmap.close();
            return;
          }
          loaded.push(tile);
          setTiles((t) => ({ ...t, [name]: tile }));
        } catch {
          // An unreadable file just shows no picture.
        }
      }
    })();
    return () => {
      cancelled = true;
      for (const t of loaded) t.bitmap?.close();
      setTiles({});
    };
    // onPage follows from page.
  }, [page]);

  const rejected = onPage.filter((n) => summaries[n]?.status === 'skipped').length;
  const accepted = onPage.filter((n) => summaries[n]?.status === 'done').length;

  function toggle(name: string) {
    const status = summaries[name]?.status;
    if (status === 'auto-masked' || status === 'done') void setImageStatus(name, 'skipped');
    else if (status === 'skipped') void setImageStatus(name, 'auto-masked');
  }

  function acceptRest() {
    for (const name of onPage) if (summaries[name]?.status === 'auto-masked') void setImageStatus(name, 'done');
  }

  return (
    <Modal title={`Check auto-masked images (${names.length.toLocaleString()})`} onClose={onClose} wide>
      <p className="small">
        The outlines can’t tell whether an object is damaged or cut off by the edge of the picture. <strong>Click an image to reject it</strong> (it is marked Skipped and left out
        of exports); click again to undo. Double-click opens it.
      </p>
      {names.length === 0 ? (
        <p className="muted">No auto-masked images.</p>
      ) : (
        <div className="thumb-grid">
          {onPage.map((name) => {
            const t = tiles[name];
            const status = summaries[name]?.status;
            const state = status === 'skipped' ? 'rejected' : status === 'done' ? 'accepted' : 'ok';
            return (
              <button
                key={name}
                className={`thumb-tile tile-${state}`}
                onClick={() => toggle(name)}
                onDoubleClick={() => {
                  onClose();
                  void goTo(name);
                }}
                title={`${name}${state === 'rejected' ? ' · rejected (click to undo)' : ' · click to reject'}`}
                aria-pressed={state === 'rejected'}
              >
                <OutlineThumb bitmap={t?.bitmap ?? null} polygon={t?.polygon ?? []} imageWidth={t?.width ?? 4} imageHeight={t?.height ?? 3} tone={state === 'rejected' ? 'rejected' : 'ok'} size={THUMB} />
                <span className="thumb-caption">{state === 'rejected' ? 'Rejected' : state === 'accepted' ? 'Done' : name}</span>
              </button>
            );
          })}
        </div>
      )}
      <div className="modal-actions">
        <span className="muted small grow">
          Page {page + 1} of {pages}
          {rejected ? ` · ${rejected} rejected` : ''}
          {accepted ? ` · ${accepted} marked done` : ''}
        </span>
        <button onClick={acceptRest} disabled={!onPage.some((n) => summaries[n]?.status === 'auto-masked')} title="Mark the images on this page you haven’t rejected as done (checked by a person)">
          Mark the rest done
        </button>
        <button onClick={() => setPage(page - 1)} disabled={page === 0}>
          ‹ Previous
        </button>
        <button className="primary" onClick={() => setPage(page + 1)} disabled={page >= pages - 1}>
          Next ›
        </button>
      </div>
    </Modal>
  );
}
