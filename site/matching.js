// What rapidfuzz and scipy do for align.py, for the browser. tests/test_browser.py compares the answers.
// Texts are compared by code point, as in Python.

const points = (text) => Uint32Array.from(text, (char) => char.codePointAt(0));

function countOf(codes) {
  const counts = new Map();
  for (const code of codes) counts.set(code, (counts.get(code) ?? 0) + 1);
  return counts;
}

/** No common subsequence can be longer than the number of characters that both texts have. */
function sharedCharacters(a, b) {
  const [few, many] = a.size <= b.size ? [a, b] : [b, a];
  let shared = 0;
  for (const [code, count] of few) shared += Math.min(count, many.get(code) ?? 0);
  return shared;
}

/** For each character, the places where it occurs, as bits in 32-bit words. */
function bitMasks(codes) {
  const words = Math.ceil(codes.length / 32);
  const masks = new Map();
  codes.forEach((code, place) => {
    if (!masks.has(code)) masks.set(code, new Uint32Array(words));
    masks.get(code)[place >>> 5] |= 1 << (place & 31);
  });
  return masks;
}

function bitCount(word) {
  word -= (word >>> 1) & 0x55555555;
  word = (word & 0x33333333) + ((word >>> 2) & 0x33333333);
  return Math.imul((word + (word >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** Length of the longest common subsequence (Hyyrö 2004). `length` is the size of the masked text. */
function commonLength(masks, length, other) {
  const words = Math.ceil(length / 32);
  const state = new Uint32Array(words).fill(0xffffffff);
  for (const code of other) {
    const mask = masks.get(code);
    if (!mask) continue;
    let carry = 0;
    for (let word = 0; word < words; word++) {
      const before = state[word];
      const hits = (before & mask[word]) >>> 0;
      const sum = before + hits + carry;
      carry = sum > 0xffffffff ? 1 : 0;
      state[word] = (sum | (before & ~mask[word])) >>> 0;
    }
  }
  let common = 0;
  for (let word = 0; word < words; word++) {
    const used = word === words - 1 && length % 32 ? 2 ** (length % 32) - 1 : 0xffffffff;
    common += bitCount(~state[word] & used);
  }
  return common;
}

/** 2 * common / total for every pair, row by row. Pairs that cannot reach 0.5 are left at 0. */
export function similarities(old, fresh) {
  const describe = (text) => {
    const codes = points(text);
    return { codes, counts: countOf(codes) };
  };
  const columns = fresh.map(describe);
  const scores = new Float32Array(old.length * columns.length);
  old.map(describe).forEach((row, at) => {
    const masks = bitMasks(row.codes);
    columns.forEach((column, place) => {
      const total = row.codes.length + column.codes.length;
      const index = at * columns.length + place;
      if (!total) scores[index] = 1;
      else if (4 * Math.min(row.codes.length, column.codes.length) >= total && 4 * sharedCharacters(row.counts, column.counts) >= total)
        scores[index] = (2 * commonLength(masks, row.codes.length, column.codes)) / total;
    });
  });
  return scores;
}

/** The best similarity of `part` with a stretch of `whole` that is no longer than `part`. */
function bestStretch(part, whole) {
  const masks = bitMasks(part);
  const size = part.length;
  let best = 0;
  const attempt = (start, end) => {
    const length = end - start;
    if ((2 * length) / (size + length) <= best) return;
    const common = commonLength(masks, size, whole.subarray(start, end));
    best = Math.max(best, (2 * common) / (size + length));
  };
  for (let start = 0; start + size <= whole.length && best < 1; start++) attempt(start, start + size);
  for (let length = size - 1; length > 0 && best < 1; length--) {
    attempt(0, length);
    attempt(whole.length - length, whole.length);
  }
  return best;
}

/** partial_ratio for a part that is not longer than the whole. Scores below 0.8 may be given as 0. */
export function coverage(partText, wholeText) {
  const [part, whole] = [points(partText), points(wholeText)];
  if (!part.length) return whole.length ? 0 : 1;
  const shared = sharedCharacters(countOf(part), countOf(whole));
  if ((2 * shared) / (part.length + shared) < 0.8) return 0;
  const best = bestStretch(part, whole);
  return part.length === whole.length ? Math.max(best, bestStretch(whole, part)) : best;
}

/** Linear sum assignment: shortest augmenting paths, in the same order as scipy so that ties agree. */
export function assign(costs, rows, columns) {
  if (columns < rows) {
    const turned = new Float64Array(costs.length);
    for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) turned[j * rows + i] = costs[i * columns + j];
    const [left, right] = assign(turned, columns, rows);
    const pairs = right.map((row, index) => [row, left[index]]).sort((a, b) => a[0] - b[0]);
    return [pairs.map((pair) => pair[0]), pairs.map((pair) => pair[1])];
  }
  const u = new Float64Array(rows);
  const v = new Float64Array(columns);
  const path = new Int32Array(columns).fill(-1);
  const columnOf = new Int32Array(rows).fill(-1);
  const rowOf = new Int32Array(columns).fill(-1);
  const shortest = new Float64Array(columns);
  const remaining = new Int32Array(columns);
  for (let current = 0; current < rows; current++) {
    shortest.fill(Infinity);
    for (let index = 0; index < columns; index++) remaining[index] = columns - index - 1;
    const seenRows = [];
    const seenColumns = [];
    let left = columns;
    let lowest = 0;
    let row = current;
    let sink = -1;
    while (sink === -1) {
      seenRows.push(row);
      const reached = lowest;
      lowest = Infinity;
      let chosen = -1;
      for (let index = 0; index < left; index++) {
        const column = remaining[index];
        const cost = reached + costs[row * columns + column] - u[row] - v[column];
        if (cost < shortest[column]) {
          path[column] = row;
          shortest[column] = cost;
        }
        if (shortest[column] < lowest || (shortest[column] === lowest && rowOf[column] === -1)) {
          lowest = shortest[column];
          chosen = index;
        }
      }
      const column = remaining[chosen];
      if (rowOf[column] === -1) sink = column;
      else row = rowOf[column];
      seenColumns.push(column);
      remaining[chosen] = remaining[--left];
    }
    u[current] += lowest;
    for (const seen of seenRows) if (seen !== current) u[seen] += lowest - shortest[columnOf[seen]];
    for (const seen of seenColumns) v[seen] -= lowest - shortest[seen];
    for (let column = sink; ; ) {
      const from = path[column];
      rowOf[column] = from;
      [columnOf[from], column] = [column, columnOf[from]];
      if (from === current) break;
    }
  }
  return [Array.from(columnOf.keys()), Array.from(columnOf)];
}
