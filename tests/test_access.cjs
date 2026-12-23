const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(__dirname + '/../sage_realtime/server/web/app.js', 'utf8');
const storage = new Map([['duplex-settings', '{"voice":"test"}']]);
for (const suffix of ['#token=a%2Bb%2F%3D', '?token=a%2Bb%2F%3D', '']) {
  const page = {
    URL, URLSearchParams, TextEncoder, btoa,
    location: new URL('https://example.invalid/' + suffix),
    history: { replaceState(_, title, url) { page.location = url; } },
    WebSocket: class { constructor(url, protocols) { Object.assign(this, {url, protocols}); } },
    localStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
  };
  vm.runInNewContext(source.slice(0, source.indexOf('function saveSettings')), page);
  const ws = page.openSocket('/ws');
  assert.equal(ws.url, '/ws');
  assert.equal(page.location.href, 'https://example.invalid/');
  if (suffix) {
    assert.deepEqual([...ws.protocols], ['sage.v1', 'sage.auth.' + Buffer.from('a+b/=').toString('base64url')]);
  } else assert.equal(ws.protocols, undefined);
  assert.equal(page.stored().voice, 'test');
  assert.equal(storage.has('duplex-settings'), false);
  assert.equal(storage.get('sage-settings'), '{"voice":"test"}');
}
console.log('PASS');
