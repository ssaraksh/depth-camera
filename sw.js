// Offline cache for the app shell. Network first, cache as fallback.
const CACHE = 'depth-camera-v15';
const FILES = ['./', './index.html', './style.css', './app.js', './heic.js', './jpeg.js', './bokeh.js', './manifest.json', './icon.png'];
self.addEventListener('install', e => { self.skipWaiting(); e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES))); });
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(keys => Promise.all(keys.filter(k => k.startsWith('depth-camera-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== self.location.origin) return;
  // cache: 'no-cache' makes Safari revalidate with the server instead of reusing
  // its 10-minute HTTP cache, so a new deploy shows up on the next launch.
  e.respondWith(fetch(e.request, { cache: 'no-cache' }).then(r => { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r; })
    .catch(() => caches.match(e.request)));
});
