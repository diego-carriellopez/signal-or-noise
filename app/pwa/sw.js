/* Service worker of the console, so it installs as an app on the tablet. Network only for the
   data (market figures must be live); the page itself is kept to show a clear message offline. */
const CACHE = 'signal-or-noise-shell-1';
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.add(new Request('./', {cache: 'reload'}))).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || !url.href.startsWith(self.registration.scope)) return;
  if (e.request.mode === 'navigate')
    e.respondWith(fetch(e.request).catch(() => caches.match('./')));
});
