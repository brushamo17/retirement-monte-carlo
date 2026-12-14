// Runs the Python simulator in a background thread (a module Web Worker), so the
// page stays responsive while thousands of retirements are simulated.
//
// What happens here:
//   1. Load Pyodide (Python compiled to WebAssembly) and NumPy from the Pyodide CDN.
//   2. Download retirement_mc.zip (the package itself, built by tools/build_demo.py)
//      and unpack it where Python can import it.
//   3. Wait for messages from the page: { id, fn, payload }, where fn is "setup",
//      "run" or "grid" and payload is a JSON string. Call retirement_mc.web.<fn>(payload)
//      and send the JSON string it returns back as { id, result }.
//
// All the modelling lives in retirement_mc/web.py and the rest of the package.

const PYODIDE_VERSION = "314.0.8";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

async function start() {
  postMessage({ type: "status", text: "Downloading Python…" });
  const { loadPyodide } = await import(PYODIDE_URL + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });

  postMessage({ type: "status", text: "Loading NumPy…" });
  await pyodide.loadPackage("numpy");

  postMessage({ type: "status", text: "Loading the simulator…" });
  const response = await fetch(new URL("retirement_mc.zip", import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`retirement_mc.zip: HTTP ${response.status}`);
  pyodide.unpackArchive(await response.arrayBuffer(), "zip");

  const versions = pyodide.runPython(
    "import sys, numpy; f'Python {sys.version.split()[0]} · NumPy {numpy.__version__}'"
  );
  return { web: pyodide.pyimport("retirement_mc.web"), versions };
}

const ready = start();
ready.then(
  ({ versions }) => postMessage({ type: "ready", text: versions }),
  (err) => postMessage({ type: "fatal", text: String(err) })
);

onmessage = async (event) => {
  const { id, fn, payload } = event.data;
  let result;
  try {
    const { web } = await ready;
    result = web[fn](payload);
  } catch (err) {
    result = JSON.stringify({ ok: false, error: String(err) });
  }
  postMessage({ id, result });
};
