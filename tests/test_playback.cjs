// Exercise actual scheduling, capture counter and final reports without a speaker.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const read = file => fs.readFileSync(__dirname + '/../sage_realtime/server/web/' + file, 'utf8');
const source = read('app.js');
const sent = [];
const page = {
  ctx: {
    currentTime: 0,
    createBuffer: (_, length, rate) => ({ duration: length / rate, copyToChannel() {} }),
    createBufferSource: () => ({ connect() {}, start() {}, stop() {} }),
  },
  performance, players: [], nextPlay: 0, lastPiece: 0, sent: 1, startedAt: 1,
  $: () => ({ checked: true }), node: { port: {} },
  ws: { readyState: 1, send: data => sent.push(JSON.parse(data)) },
};
vm.createContext(page);
vm.runInContext(source.slice(source.indexOf('const LEAD'), source.indexOf('const queued =')), page);
vm.runInContext(source.slice(source.indexOf('node.port.onmessage'), source.indexOf('const silent =')), page);
page.play(new Float32Array(24000), 'r');
page.play(new Float32Array(12000), 'r');
page.ctx.currentTime = .45;
page.node.port.onmessage({ data: 4000 });
assert.deepEqual(sent.pop(), { type: 'sage.playback', reply_id: 'r', played_ms: 250, at_sample: 20000, queued_ms: 1250 });
page.ctx.currentTime = 1.45;
page.node.port.onmessage({ data: 8000 });
assert.equal(sent.pop().played_ms, 1250);
page.hush();
assert.equal(sent.pop().queued_ms, 0);
page.node.port.onmessage({ data: 12000 });
assert.equal(sent.length, 0);
page.play(new Float32Array(24000), 'finished');
page.ctx.currentTime += 2;
page.reportPlayback();
assert.equal(sent.pop().queued_ms, 0);
page.reportPlayback();
assert.equal(sent.length, 0);
let capture;
vm.runInNewContext(read('capture.js'), {
  sampleRate: 48000, AudioWorkletProcessor: class {},
  registerProcessor: (_, Capture) => { capture = new Capture(); },
});
const messages = [];
capture.port = { postMessage: m => messages.push(m) };
for (let i = 0; i < 375; i++) capture.process([[new Float32Array(128)]]);
assert.equal(messages.pop().length, 16000);
assert.equal(messages.length, 4);
assert.equal(messages.pop(), 16000);
console.log('PASS');
