// Thin promise client over the compiled engine worker.

export function createEngine() {
  const worker = new Worker(new URL("./engine-worker.js", import.meta.url), { type: "module" });
  let seq = 0;
  const pending = new Map();
  let dead = null;

  worker.onmessage = ev => {
    const { id, result, error } = ev.data || {};
    const p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    if (error) p.reject(new Error(error));
    else p.resolve(result);
  };
  worker.onerror = ev => {
    dead = new Error(ev.message || "engine worker failed to load");
    for (const [, p] of pending) p.reject(dead);
    pending.clear();
  };

  return {
    call(cmd, ...args) {
      if (dead) return Promise.reject(dead);
      const id = ++seq;
      const transfer = [];
      for (const a of args) {
        if (a instanceof Uint8Array) transfer.push(a.buffer);
      }
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, cmd, args }, transfer);
      });
    },
    close() { worker.terminate(); },
  };
}
