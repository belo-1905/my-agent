const VERSION = "agent-shell-v3";
const ASSETS = "agent-assets-v3";
const SHELL = ["./", "./index.html", "./app.js", "./manifest.webmanifest", "./icon.svg"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(VERSION).then(async (c) => {
    for (const u of SHELL) { try { await c.add(u); } catch (_) {} }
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
    e.respondWith(caches.match(req).then((r) => r || fetch(req).then((resp) => {
      const copy = resp.clone(); caches.open(ASSETS).then((c) => c.put(req, copy)); return resp;
    }).catch(() => caches.match(req))));
    return;
  }
  if (url.origin !== location.origin) return;
  e.respondWith(caches.match(req).then((r) => r || fetch(req).then((resp) => {
    if (resp.ok) { const copy = resp.clone(); caches.open(ASSETS).then((c) => c.put(req, copy)); }
    return resp;
  }).catch(() => caches.match("./index.html"))));
});
