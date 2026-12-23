# Deploying a worker

Run one service process and one admission authority per GPU. Give each worker
its own listening address and expose just its GPU to that process, or pass a
process-visible device index to `CudaTelemetry`. Do not run multiple application
workers against the same GPU. Their reservations and allocator peak counters
are independent. Other programs can still consume memory on the card.

## Routing contract

1. Read `GET /api/health` and use the `worker` object. In process,
   `Service.snapshot()` returns the same information as a frozen
   `WorkerSnapshot`. A snapshot holds no seat and can immediately become stale.
2. Match the required protocol, capabilities, model and precision. Choose a
   worker with `accepting` true and spare seats, using load to break ties.
3. Forward the authenticated handshake to that worker. On `/v1/realtime` it
   reserves before accepting the WebSocket. A 503 means capacity changed or
   the worker is unavailable. Refresh and try another compatible worker before
   connection establishment. A 401 is an authentication failure. The browser
   endpoint `/ws` retains its own in-band busy or starting response and 1013 close.
4. Pin the socket and all session traffic to that worker. There is no session
   migration or separate reserve/release RPC. Both transports use
   `Admission.reservation(slot)` on the worker event loop. Each successful
   claim covers setup through disconnect and releases exactly once on exit,
   including cancellation and exceptions. Refused claims release nothing.

| Field | Meaning |
| --- | --- |
| `worker_id` | Opaque deployment ID, defaulting to a random UUID per service instance. Supply a unique stable ID for discovery across restarts. |
| `protocol`, `capabilities`, `model` | Same version, feature names and model ID as Realtime session creation. |
| `precision` | Runtime language model bits, falling back to configured bits while unloaded. |
| `seats_total` | Effective conversation limit. The original single-stream vocoder always has one seat when loaded. |
| `seats_reserved`, `seats_free` | Handshakes plus live sessions, and total minus reserved. |
| `load` | Same as top-level load. Busy fraction over 10 seconds, worst wait in seconds over one minute, and device reserved and total GiB when available. |
| `accepting` | Whether one more reservation would succeed at sampling time. See top-level `busy_reason` for a refusal. |

Free seats can coexist with `accepting=false`. Startup or precision reload
refuses with `starting`. A precision change requires no reservations, including
handshakes. The ceiling refuses with `full`. The memory guard applies even to
the first caller and accounts for other programs, recent peak allocation,
per-conversation cost and headroom. A shortfall refuses with `memory`.
Projected busy share and recent wait can refuse additional callers with
`loaded`. Pressure leaves existing sessions in place. Poll again as load falls,
memory becomes available or the model finishes loading.

## Packaging and ownership

Use `create_app(config, service_factory=...)` with a callable taking the validated
process configuration. For example, a deployment with external retention can use

```python
from functools import partial
from sage_realtime.server.admission import CudaTelemetry
from sage_realtime.server.app import Service, create_app

def build(config, worker_id, index):
    factory = partial(Service, worker_id=worker_id, telemetry=CudaTelemetry(index),
                      sweeper_factory=None)
    return create_app(config, service_factory=factory)
```

- Set checkpoint, voice, VAD, sound, prompt and recording paths for the deployment.
  The Docker example's mounts, provider address and local transcriber are optional
  deployment choices. Omit assist configuration for client-owned assistance.
- `reference_factory(config)` creates shared providers. `hosted_factory` creates
  a client per session with the same arguments as `Hosted`. It receives the
  reference, link, display callback, transport mode, camera, names, review
  options, clock and ID factory. The default client selects the demo agent,
  input format and review policy. An explicit driver factory override for the
  hosted client takes precedence over the service default.
- `store_factory(root, ttl_days, also_sweep, keep_frames=...)` defaults to
  `Store`. The default `sweeper_factory(store)` returns an hourly cleanup
  coroutine cancelled at shutdown. Use separate recording roots or run one
  cleanup owner for overlapping roots, passing `None` on all other workers.
- `runtime_factory(config, device_index)` runs on the model thread for initial
  load and every precision reload. The default sets one CPU thread, selects
  the device if specified and calls `Runtime.load`. A replacement controls
  its own thread settings and allocator cleanup. Supply matching
  `DeviceTelemetry` for device-local memory readings and peak resets.
  The standalone CLI owns its diagnostic signal handler. Embedded applications
  can construct the app without installing it.
