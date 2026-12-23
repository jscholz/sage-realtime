// Run the demo handler with a minimal DOM and WebSocket.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(__dirname + '/../sage_realtime/server/web/app.js', 'utf8');
const handler = source.match(/function onMessage\(event\) \{[\s\S]*?\n\}/)[0];
const sent = [];
const page = {
  held: null,
  add: node => node,
  el: () => ({ remove() { this.removed = true; } }),
  crypto: require('node:crypto'),
  ws: { send: data => sent.push(JSON.parse(data)) },
};
vm.runInNewContext(handler, page);
const receive = (type, id) => page.onMessage({ data: JSON.stringify({ type, id }) });
receive('held', 'first');
const first = page.held;
receive('held', 'second');
assert.equal(first.removed, true);
first.onclick();
page.held.onclick();
assert.equal(page.held.disabled, true);
page.held.onclick();
assert.deepEqual(sent.map(m => m.sage.held_id), ['second']);
receive('held_dropped', 'second');
assert.equal(page.held, null);
page.pill = () => {};
page.quiet = true;
page.el = (tag, cls, text) => ({text});
page.add = node => { page.last = node.text; };
page.onMessage({data: JSON.stringify({type: 'supervisor', decision: 'future', reason: 'new reason'})});
assert.equal(page.last, 'future · new reason');
assert.equal(page.quiet, true);
console.log('PASS');
