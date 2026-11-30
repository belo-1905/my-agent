const VERSION = "agent-shell-v6";
const ASSETS = "agent-assets-v6";
const SHELL = ["./", "./index.html", "./app.js", "./manifest.webmanifest", "./icon.svg"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(VERSION).then(async (c) => {
    for (const u of SHELL) { try { const r = await fetch(u, { cache: "reload" }); if (r.ok) await c.put(u, r); } catch (_) {} }
  }).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k !== VERSION && k !== ASSETS).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (/cdn\.jsdelivr\.net$/.test(url.host)) {
    e.respondWith(caches.match(req).then((r) => r || fetch(req, { cache: "reload" }).then((resp) => {
      const copy = resp.clone(); caches.open(ASSETS).then((c) => c.put(req, copy)); return resp;
    }).catch(() => caches.match(req))));
    return;
  }
  if (url.origin !== location.origin) return;
  e.respondWith(caches.match(req).then((r) => r || fetch(req, { cache: "reload" }).then((resp) => {
    if (resp.ok) { const copy = resp.clone(); caches.open(ASSETS).then((c) => c.put(req, copy)); }
    return resp;
  }).catch(() => caches.match("./index.html"))));
});
