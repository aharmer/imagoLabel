// The browser build of ONNX Runtime has no double-precision kernels, on the GPU or the CPU, so a
// model that uses them fails to load ("Can't create a session ... Provider type for Cast node ...
// is not set"). OWLv2's export converts its class logits to double for one masking step and back
// to float: /class_head/Cast (to double), a double Constant (-1e6), Where, Cast back to float.
// Doing that step in float gives the same logits, so rewrite those nodes in the model bytes before
// the session is created. Every edit keeps each message's length, so nothing else moves.

const FIELD = {
  modelGraph: 7,
  graphNode: 1,
  graphValueInfo: 13,
  valueInfoType: 2,
  typeTensor: 1,
  tensorElemType: 1,
  nodeOpType: 4,
  nodeAttribute: 5,
  attrName: 1,
  attrInt: 3,
  attrTensor: 5,
  tensorDataType: 2,
  tensorRawData: 9,
  tensorDocString: 12,
} as const;
const DOUBLE = 11;
const FLOAT = 1;

interface Field {
  field: number;
  wire: number;
  /** Where the field's tag starts. */
  start: number;
  /** Where its value (varint or bytes) starts. */
  value: number;
  /** Just past the field. */
  end: number;
}

function varint(buf: Uint8Array, pos: number): [number, number] {
  let value = 0;
  let scale = 1;
  for (;;) {
    const byte = buf[pos++];
    value += (byte & 0x7f) * scale;
    if (byte < 0x80) return [value, pos];
    scale *= 128;
  }
}

function fields(buf: Uint8Array, start: number, end: number): Field[] {
  const out: Field[] = [];
  let pos = start;
  while (pos < end) {
    const [tag, value] = varint(buf, pos);
    const wire = tag % 8;
    let fieldEnd: number;
    let valueStart = value;
    if (wire === 0) fieldEnd = varint(buf, value)[1];
    else if (wire === 1) fieldEnd = value + 8;
    else if (wire === 5) fieldEnd = value + 4;
    else if (wire === 2) {
      const [length, data] = varint(buf, value);
      valueStart = data;
      fieldEnd = data + length;
    } else throw new Error(`Unexpected protobuf wire type ${wire}`);
    out.push({ field: Math.floor(tag / 8), wire, start: pos, value: valueStart, end: fieldEnd });
    pos = fieldEnd;
  }
  return out;
}

const text = (buf: Uint8Array, f: Field) => new TextDecoder().decode(buf.subarray(f.value, f.end));

/** Rewrite a scalar double tensor as a float one in the same number of bytes. */
function floatTensor(buf: Uint8Array, start: number, end: number): boolean {
  const parts = fields(buf, start, end);
  const type = parts.find((f) => f.field === FIELD.tensorDataType && f.wire === 0);
  const raw = parts.find((f) => f.field === FIELD.tensorRawData && f.wire === 2);
  if (!type || varint(buf, type.value)[0] !== DOUBLE || !raw || raw.end - raw.value !== 8) return false;
  const value = new DataView(buf.buffer, buf.byteOffset + raw.value, 8).getFloat64(0, true);
  const kept = parts.filter((f) => f !== type && f !== raw).map((f) => buf.slice(f.start, f.end));
  const number = new Uint8Array(4);
  new DataView(number.buffer).setFloat32(0, value, true);
  const pieces = [...kept, Uint8Array.of(FIELD.tensorDataType << 3, FLOAT), Uint8Array.of((FIELD.tensorRawData << 3) | 2, 4), number];
  // Fill the bytes that are left over with a doc string, which ONNX Runtime ignores.
  const slack = end - start - pieces.reduce((n, p) => n + p.length, 0) - 2;
  if (slack < 0 || slack > 127) return false;
  pieces.push(Uint8Array.of((FIELD.tensorDocString << 3) | 2, slack), new Uint8Array(slack).fill(0x20));
  let pos = start;
  for (const p of pieces) {
    buf.set(p, pos);
    pos += p.length;
  }
  return true;
}

/** The first field with this number, as a length-delimited message. */
const child = (buf: Uint8Array, parent: Field, field: number) => fields(buf, parent.value, parent.end).find((f) => f.field === field && f.wire === 2);

/**
 * Turn double-precision Cast targets, double scalar Constants and the declared types of the values
 * between them into float, in place. Returns how many entries changed.
 */
export function removeDoubles(buf: Uint8Array): number {
  const graph = fields(buf, 0, buf.length).find((f) => f.field === FIELD.modelGraph && f.wire === 2);
  if (!graph) return 0;
  let changed = 0;
  for (const node of fields(buf, graph.value, graph.end)) {
    if (node.field === FIELD.graphValueInfo && node.wire === 2) {
      // The exporter records the type of intermediate values too, and ONNX Runtime checks them.
      const type = child(buf, node, FIELD.valueInfoType);
      const tensor = type && child(buf, type, FIELD.typeTensor);
      const elem = tensor && fields(buf, tensor.value, tensor.end).find((f) => f.field === FIELD.tensorElemType && f.wire === 0);
      if (elem && buf[elem.value] === DOUBLE) {
        buf[elem.value] = FLOAT;
        changed++;
      }
      continue;
    }
    if (node.field !== FIELD.graphNode || node.wire !== 2) continue;
    const parts = fields(buf, node.value, node.end);
    const opType = parts.find((f) => f.field === FIELD.nodeOpType);
    const op = opType ? text(buf, opType) : '';
    if (op !== 'Cast' && op !== 'Constant') continue;
    for (const attr of parts) {
      if (attr.field !== FIELD.nodeAttribute) continue;
      const attrParts = fields(buf, attr.value, attr.end);
      const name = attrParts.find((f) => f.field === FIELD.attrName);
      const attrName = name ? text(buf, name) : '';
      if (op === 'Cast' && attrName === 'to') {
        const to = attrParts.find((f) => f.field === FIELD.attrInt && f.wire === 0);
        // A one-byte varint, so it can be overwritten in place.
        if (to && buf[to.value] === DOUBLE) {
          buf[to.value] = FLOAT;
          changed++;
        }
      } else if (op === 'Constant' && attrName === 'value') {
        const tensor = attrParts.find((f) => f.field === FIELD.attrTensor && f.wire === 2);
        if (tensor && floatTensor(buf, tensor.value, tensor.end)) changed++;
      }
    }
  }
  return changed;
}
