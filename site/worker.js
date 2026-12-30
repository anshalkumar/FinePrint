// FinePrint in the browser: the Python package runs in Pyodide, the network in ONNX Runtime Web.
// Everything is loaded from this site, and the texts never leave the page.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { loadPyodide } from "./vendor/pyodide/pyodide.mjs";
import * as matching from "./matching.js";

const here = (path) => new URL(path, import.meta.url).href;
const BATCH = 8;

async function bytes(path) {
  const answer = await fetch(here(path));
  if (!answer.ok) throw new Error(`${path} could not be loaded (status ${answer.status}).`);
  return answer.arrayBuffer();
}

async function startNetwork() {
  ort.env.wasm.numThreads = 1; // more threads need headers that a static host does not send
  ort.env.wasm.wasmPaths = here("./vendor/");
  return ort.InferenceSession.create(new Uint8Array(await bytes("./model.onnx")));
}

async function startPython() {
  const { numpy } = JSON.parse(new TextDecoder().decode(await bytes("./vendor/files.json")));
  const [python, code] = await Promise.all([
    loadPyodide({ indexURL: here("./vendor/pyodide/") }),
    bytes("./fineprint.zip"),
  ]);
  await python.loadPackage(here(`./vendor/${numpy}`));
  python.registerJsModule("fineprint_js", matching);
  python.unpackArchive(code, "zip", { extractDir: "/home/pyodide" });
  return python.runPython("from fineprint.browser import Comparison; Comparison");
}

let engine = null;
function start() {
  engine ??= Promise.all([startNetwork(), startPython()]).catch((error) => {
    engine = null; // a second click tries again
    throw error;
  });
  return engine;
}

/** One logit for each [token ids, type ids]. Texts of similar length share a batch. */
async function run(network, inputs, tell) {
  const logits = new Float32Array(inputs.length);
  const order = inputs.map((_, index) => index).sort((a, b) => inputs[a][0].length - inputs[b][0].length);
  for (let start = 0; start < order.length; start += BATCH) {
    tell({ done: start, total: order.length });
    const chosen = order.slice(start, start + BATCH);
    const width = Math.max(...chosen.map((index) => inputs[index][0].length));
    const shape = [chosen.length, width];
    const [ids, mask, types] = [0, 1, 2].map(() => new BigInt64Array(chosen.length * width));
    chosen.forEach((index, row) => {
      inputs[index][0].forEach((id, place) => {
        ids[row * width + place] = BigInt(id);
        mask[row * width + place] = 1n;
        types[row * width + place] = BigInt(inputs[index][1][place]);
      });
    });
    const answer = await network.run({
      input_ids: new ort.Tensor("int64", ids, shape),
      attention_mask: new ort.Tensor("int64", mask, shape),
      token_type_ids: new ort.Tensor("int64", types, shape),
    });
    const step = answer.logits.data.length / chosen.length;
    chosen.forEach((index, row) => (logits[index] = answer.logits.data[row * step]));
  }
  return logits;
}

async function diff({ old, new: fresh, doc_type: type }, tell) {
  const [network, Comparison] = await start();
  tell({ reading: true });
  const comparison = Comparison(old, fresh, type);
  try {
    const logits = await run(network, JSON.parse(comparison.prepare()), tell);
    return JSON.parse(comparison.finish(logits));
  } finally {
    comparison.destroy();
  }
}

self.addEventListener("message", async ({ data }) => {
  const tell = (progress) => self.postMessage({ progress });
  try {
    self.postMessage({ report: await diff(data, tell) });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
});
