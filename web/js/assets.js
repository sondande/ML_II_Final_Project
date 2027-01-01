// Fetches a model file and refuses it unless it is the one the code was checked with.

export async function verified(
  /** @type {{path: string, sha256: string}} */ { path, sha256 },
  /** @type {URL} */ base,
) {
  // The hash in the address makes a changed model a new file to the phone's cache.
  const url = new URL(`${path}?v=${sha256.slice(0, 16)}`, base);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const found = Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
  if (found !== sha256) {
    // Forget a damaged copy, so the next visit downloads it again.
    for (const name of (await globalThis.caches?.keys()) ?? []) {
      await (await caches.open(name)).delete(url);
    }
    throw new Error(`${path} is not the file this page was built for`);
  }
  return bytes;
}
