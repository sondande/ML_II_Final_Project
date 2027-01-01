// Keeps the app and its models on the phone, so it opens offline after the first visit.

const CACHE = "bmi-v1";

self.addEventListener("install", () => /** @type {any} */ (self).skipWaiting());
self.addEventListener("activate", (/** @type {any} */ event) =>
  event.waitUntil(/** @type {any} */ (self).clients.claim()),
);

self.addEventListener("fetch", (/** @type {any} */ event) => {
  const { request } = event;
  if (request.method !== "GET" || !request.url.startsWith(self.location.origin)) return;
  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE);
      const kept = await cache.match(request);
      // A model's address carries its hash, so the copy on the phone is as good as the server's.
      const model = new URL(request.url).searchParams.has("v");
      if (kept && model) return kept;
      try {
        const fresh = await fetch(request);
        if (fresh.ok) {
          if (model) await cache.delete(request, { ignoreSearch: true });
          await cache.put(request, fresh.clone());
        }
        return fresh;
      } catch (error) {
        if (kept) return kept;
        throw error;
      }
    })(),
  );
});
