// Runs the compiled mooncv engine off the main thread. Built by docs.yml from
// src/examples/browser/ into ../engine/mooncv.js; the page never re-implements
// an operator, it only paints what these calls answer.

import * as engine from "../engine/mooncv.js";

self.onmessage = ev => {
  const { id, cmd, args } = ev.data || {};
  if (!id || typeof engine[cmd] !== "function") {
    self.postMessage({ id, error: "unknown engine command" });
    return;
  }
  try {
    const result = engine[cmd](...(args || []));
    if (result instanceof Uint8Array) {
      self.postMessage({ id, result }, [result.buffer]);
    } else {
      self.postMessage({ id, result });
    }
  } catch (err) {
    self.postMessage({ id, error: String(err && err.message ? err.message : err) });
  }
};
