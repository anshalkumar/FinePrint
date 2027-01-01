// FinePrint in the browser: the Python package runs in Pyodide, the networks in ONNX Runtime Web.
// Everything is loaded from this site, and neither texts nor questions leave the page.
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

ort.env.wasm.numThreads = 1; // more threads need headers that a static host does not send
ort.env.wasm.wasmPaths = here("./vendor/");

/** Keeps the result of `load`, but forgets a failure so that a second click tries again. */
function once(load) {
  let result = null;
  return () =>
    (result ??= load().catch((error) => {
      result = null;
      throw error;
    }));
}

const startNetwork = (path) => async () => ort.InferenceSession.create(new Uint8Array(await bytes(path)));
const networks = {
  edits: once(startNetwork("./model.onnx")), // FinePrint's own model
  answers: once(startNetwork("./answers.onnx")), // matches questions with clauses
};

const python = once(async () => {
  const { numpy } = JSON.parse(new TextDecoder().decode(await bytes("./vendor/files.json")));
  const [runtime, code] = await Promise.all([
    loadPyodide({ indexURL: here("./vendor/pyodide/") }),
    bytes("./fineprint.zip"),
  ]);
  await runtime.loadPackage(here(`./vendor/${numpy}`));
  runtime.registerJsModule("fineprint_js", matching);
  runtime.unpackArchive(code, "zip", { extractDir: "/home/pyodide" });
  runtime.runPython("from fineprint.browser import Comparison, Desk");
  return { Comparison: runtime.globals.get("Comparison"), Desk: runtime.globals.get("Desk") };
});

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
  const [network, { Comparison }] = await Promise.all([networks.edits(), python()]);
  tell({ reading: true });
  const comparison = Comparison(old, fresh, type);
  try {
    const logits = await run(network, JSON.parse(comparison.prepare()), tell);
    return JSON.parse(comparison.finish(logits));
  } finally {
    comparison.destroy();
  }
}

let desk = null; // the company that the last question was about
let deskKey = null;

/** Answer `question` from `documents`, or list what matters in them if the question is null. */
async function consult({ key, documents, question }, tell) {
  const [{ Desk }] = await Promise.all([python(), networks.answers()]);
  tell({ reading: true });
  if (deskKey !== key) {
    desk?.destroy();
    desk = null;
    desk = Desk(JSON.stringify(documents));
    deskKey = key;
  }
  desk.ask(question ?? undefined); // null is not None in Pyodide, undefined is
  for (;;) {
    const step = JSON.parse(desk.step());
    if (!step.network) return step;
    desk.tell(step.network, await run(await networks[step.network](), step.inputs, tell));
  }
}

const tasks = { diff, consult };
let queue = Promise.resolve(); // one task at a time, because they share one Python
self.addEventListener("message", ({ data: { id, task, payload } }) => {
  const tell = (progress) => self.postMessage({ id, progress });
  queue = queue.then(async () => {
    try {
      self.postMessage({ id, result: await tasks[task](payload, tell) });
    } catch (error) {
      self.postMessage({ id, error: error.message });
    }
  });
});
