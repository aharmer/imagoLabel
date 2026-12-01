import { useEffect, useMemo, useState } from 'react';
import { useStore } from '../store';
import { newClassNames, parseClassList, type ClassList } from '../project/classList';
import { Modal } from './Modal';

const PREVIEW = 200;
const fmt = (n: number) => n.toLocaleString();
const plural = (n: number, one: string, many = `${one}s`) => `${fmt(n)} ${n === 1 ? one : many}`;

/** Add the classes listed in a CSV or text file, one per line, after showing what will be added. */
export function ClassListDialog({ file, onClose }: { file: File; onClose: () => void }) {
  const classes = useStore((s) => s.project.classes);
  const [list, setList] = useState<ClassList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [skipHeading, setSkipHeading] = useState(false);

  useEffect(() => {
    let live = true;
    file.text().then(
      (text) => {
        if (!live) return;
        const parsed = parseClassList(text);
        setList(parsed);
        setSkipHeading(parsed.headingLikely);
      },
      (err) => live && setError(err instanceof Error ? err.message : String(err)),
    );
    return () => {
      live = false;
    };
  }, [file]);

  const names = useMemo(() => (list ? list.names.slice(skipHeading ? 1 : 0) : []), [list, skipHeading]);
  const result = useMemo(() => newClassNames(names, classes.map((c) => c.name)), [names, classes]);

  function add() {
    useStore.getState().addClasses(result.added);
    onClose();
  }

  const skipped = [
    result.existing ? `${plural(result.existing, 'name is', 'names are')} already a class` : '',
    result.repeated ? `${plural(result.repeated, 'name appears', 'names appear')} more than once` : '',
  ].filter(Boolean);

  return (
    <Modal title="Add classes from a list" onClose={onClose}>
      {error ? (
        <p className="error">Couldn’t read {file.name}: {error}</p>
      ) : !list ? (
        <p className="muted">Reading {file.name}…</p>
      ) : list.names.length === 0 ? (
        <p>
          No class names found in <strong>{file.name}</strong>. Use a CSV or text file with one class name per line.
        </p>
      ) : (
        <>
          <p className="small">
            <strong>{file.name}</strong> lists {plural(names.length, 'name')}. Only the first column is used.
          </p>
          {list.names.length > 1 && (
            <label className="check-row">
              <input type="checkbox" checked={skipHeading} onChange={(e) => setSkipHeading(e.target.checked)} />
              The first line, “{list.names[0]}”, is a column heading, not a class
            </label>
          )}
          {result.added.length > 0 ? (
            <>
              <p className="small">
                {plural(result.added.length, 'new class', 'new classes')} will be added{skipped.length ? `; skipped because ${skipped.join(' or ')}.` : '.'}
              </p>
              <ul className="name-preview">
                {result.added.slice(0, PREVIEW).map((name) => (
                  <li key={name}>{name}</li>
                ))}
                {result.added.length > PREVIEW && <li className="muted">… and {fmt(result.added.length - PREVIEW)} more</li>}
              </ul>
              {classes.length + result.added.length > 9 && <p className="muted small">Keys 1–9 pick the first nine classes; choose the others from the list or the outline’s class menu.</p>}
            </>
          ) : (
            <p className="small">Nothing new to add: every name is already a class.</p>
          )}
        </>
      )}
      <div className="modal-actions">
        <button onClick={onClose}>Cancel</button>
        <button className="primary" onClick={add} disabled={!result.added.length}>
          Add {result.added.length ? plural(result.added.length, 'class', 'classes') : 'classes'}
        </button>
      </div>
    </Modal>
  );
}
