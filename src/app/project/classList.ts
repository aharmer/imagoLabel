// Reading a list of class names from a file: one name per line, as a single-column CSV or plain
// text. Only the first column is used, so a spreadsheet saved with extra columns still works.

/** Column headings people give a list of class names, so the first line can be recognised as one. */
const HEADINGS = /^(class(es)?|class[ _-]?names?|names?|labels?|categor(y|ies)|species|taxon|taxa|taxon[ _-]?name)$/i;

/** The first field of a CSV line: up to the first comma, semicolon or tab outside quotes. */
function firstField(line: string): string {
  const text = line.trim();
  if (!text.startsWith('"')) return text.split(/[,;\t]/)[0].trim();
  let out = '';
  for (let i = 1; i < text.length; i++) {
    if (text[i] !== '"') out += text[i];
    else if (text[i + 1] === '"') out += text[i++];
    else break;
  }
  return out.trim();
}

export interface ClassList {
  /** Every name in the file, in order, blanks dropped (the first line included). */
  names: string[];
  /** The first line looks like a column heading rather than a class. */
  headingLikely: boolean;
}

export function parseClassList(text: string): ClassList {
  const names = text
    .replace(/^﻿/, '')
    .split(/\r\n|\n|\r/)
    .map(firstField)
    .filter(Boolean);
  return { names, headingLikely: names.length > 1 && HEADINGS.test(names[0]) };
}

/** The names that would become new classes: no duplicates, none already in the project (ignoring case). */
export function newClassNames(names: string[], existing: string[]): { added: string[]; existing: number; repeated: number } {
  const seen = new Set(existing.map((n) => n.toLowerCase()));
  const added: string[] = [];
  let already = 0;
  let repeated = 0;
  const inFile = new Set<string>();
  for (const name of names) {
    const key = name.toLowerCase();
    if (inFile.has(key)) repeated++;
    else if (seen.has(key)) already++;
    else added.push(name);
    inFile.add(key);
  }
  return { added, existing: already, repeated };
}
