//! Change-event subscriptions over a dedicated connection.
//!
//! A subscription runs on its **own** TCP connection, separate from the
//! [`AsyncClient`](./client.ts)'s request/response connection: the server turns
//! a connection that issues `SUBSCRIBE` into a subscription connection that
//! rejects queries, so pushed events never race a query reply. Open one with
//! [`AsyncClient#subscribe`]; it returns an [`AsyncSubscription`], an
//! `AsyncIterableIterator` of [`Notification`]s.
//!
//! Events are NOTIFICATIONS, not authoritative state: `fields` are best-effort
//! (the `/query` read form) and large 64-bit scalars may lose precision; a
//! [`lagged`](Notification) notification means the server's bounded buffer
//! overflowed (or it is shutting down) and ≥1 event was dropped — reconcile by
//! re-querying with the [`AsyncClient`].
//!
//! Liveness: by default each subscription asks the server for heartbeats (see
//! `ClientOptions.subscriptionHeartbeatMs`). Once the server grants an
//! interval, a subscription that receives no bytes for three intervals ends
//! with a `heartbeat_timeout` error, so a half-open connection (a NAT or
//! firewall dropped the flow, or the server vanished without a FIN or RST) is
//! detected instead of looking like a quiet feed forever. Heartbeat frames are
//! never surfaced to the iterator.

import { type Socket } from "node:net";
import { performance } from "node:perf_hooks";

import { type DialOptions, dialSocket } from "./dial.ts";
import { RhypedbError } from "./errors.ts";
import {
  EVENT_FORMAT_TAG,
  HEARTBEAT_MISSES,
  encodeSubscribeFilter,
  encodeUnsubscribePayload,
  decodeEventPayload,
  decodeSubscribedPayload,
  isLegacyHeartbeatRejection,
  type ChangeKind,
  type WireEdge,
  type WireEvent,
} from "./subscribe-wire.ts";
import { FrameParser, Req, Resp, encodeFrame, decodeErrorPayload, type Frame } from "./wire.ts";

export type { ChangeKind } from "./subscribe-wire.ts";

/** How a subscription connection is dialed and negotiated (resolved client options). */
export interface SubscriptionConnectOptions extends DialOptions {
  /** The heartbeat interval to ask the server for, in ms; `undefined` = none. */
  heartbeatMs: number | undefined;
}

/** The longest delay `setTimeout` honours (2^31-1 ms); longer ones fire at once. */
const MAX_TIMER_DELAY_MS = 0x7fff_ffff;

/** A filter selecting which change events a subscription receives. */
export class SubscriptionFilter {
  typeName?: string;
  objectId?: bigint;
  kinds: ChangeKind[];
  /**
   * Drop events carrying this write origin. The wire subscribe filter cannot
   * carry it, so the client applies it CLIENT-SIDE after decode (the server still
   * sends the events; they're dropped locally). This makes `excludingOrigin()`
   * work over the network — the loop-breaker for a subscriber that also writes.
   */
  excludeOrigin?: bigint;

  private constructor(
    typeName: string | undefined,
    objectId: bigint | undefined,
    kinds: ChangeKind[],
    excludeOrigin?: bigint,
  ) {
    this.typeName = typeName;
    this.objectId = objectId;
    this.kinds = kinds;
    this.excludeOrigin = excludeOrigin;
  }

  /** All change events. */
  static all(): SubscriptionFilter {
    return new SubscriptionFilter(undefined, undefined, []);
  }

  /** Only events for one object type. */
  static forType(typeName: string): SubscriptionFilter {
    return new SubscriptionFilter(typeName, undefined, []);
  }

  /** Only events for one object (by type + id). */
  static forObject(typeName: string, objectId: bigint): SubscriptionFilter {
    return new SubscriptionFilter(typeName, objectId, []);
  }

  /** Narrow to specific change kinds (returns a new filter; empty = all kinds). */
  withKinds(...kinds: ChangeKind[]): SubscriptionFilter {
    return new SubscriptionFilter(this.typeName, this.objectId, [...kinds], this.excludeOrigin);
  }

  /**
   * Drop events carrying this write origin (returns a new filter). Applied
   * client-side after decode, so it works over the network. Tag your writes with
   * the same origin (via the engine's `*_with_origin` verbs) to skip your own.
   */
  excludingOrigin(origin: bigint): SubscriptionFilter {
    return new SubscriptionFilter(this.typeName, this.objectId, [...this.kinds], origin);
  }
}

/** A single change event (best-effort scalar `fields`; re-query for authority). */
export interface ChangeNotification {
  kind: ChangeKind;
  typeName: string;
  /** The object id (lossless from the wire's decimal-string form). */
  id: bigint;
  /** The commit version (lossless from the wire's decimal-string form). */
  version: bigint;
  /**
   * The write origin (lossless from the wire's decimal-string form), or absent
   * for an untagged write. Observational: use it to recognise a change this
   * process caused via another (writing) connection and skip it.
   */
  origin?: bigint;
  fields?: Record<string, unknown>;
  /**
   * The relationship change this event reports — a committed link or unlink,
   * delivered as an `"update"` whose `fields` are the object's as of that
   * commit — or absent for any other event. The link's source gets one with
   * its forward field; the target gets one per `@inverse` field its type
   * declares over the relation. A kind of relationship change this client does
   * not know (an `op` a newer server sends) is also absent: the event is then a
   * plain update.
   */
  edge?: EdgeChange;
}

/** A relationship of the event's object that a link or unlink changed. */
export interface EdgeChange {
  op: "link" | "unlink";
  /** The relation field on the event's object (forward, or an `@inverse`). */
  field: string;
  /** The type of the object at the other end of the edge. */
  peerType: string;
  /** The other end's id (lossless from the wire's decimal-string form). */
  peerId: bigint;
}

/** One message delivered over a [`AsyncSubscription`]. */
export type Notification =
  | { type: "change"; change: ChangeNotification }
  | { type: "lagged" };

/** Decode + validate a wire event envelope into a typed change notification. */
function changeFromWire(w: WireEvent): ChangeNotification {
  if (w.v !== EVENT_FORMAT_TAG) {
    throw new RhypedbError(
      "decode",
      `unsupported event format tag ${JSON.stringify(w.v)} (expected ${EVENT_FORMAT_TAG}) — upgrade the client`,
    );
  }
  if (w.kind !== "create" && w.kind !== "update" && w.kind !== "delete") {
    throw new RhypedbError("decode", `unknown event kind ${JSON.stringify(w.kind)}`);
  }
  let id: bigint;
  let version: bigint;
  try {
    id = BigInt(w.id);
    version = BigInt(w.version);
  } catch {
    throw new RhypedbError("decode", `invalid event id/version (${JSON.stringify(w.id)}/${JSON.stringify(w.version)})`);
  }
  const out: ChangeNotification = { kind: w.kind, typeName: w.type, id, version };
  // Origin is absent for an untagged write; present ⇒ a lossless decimal string,
  // parsed like id/version (a malformed one is a decode error, not silently dropped).
  if (w.origin !== undefined) {
    try {
      out.origin = BigInt(w.origin);
    } catch {
      throw new RhypedbError("decode", `invalid event origin ${JSON.stringify(w.origin)}`);
    }
  }
  if (w.fields !== undefined) out.fields = w.fields;
  if (w.edge !== undefined) {
    const edge = edgeFromWire(w.edge);
    if (edge !== undefined) out.edge = edge;
  }
  return out;
}

/**
 * Decode a wire edge. An `op` this client does not know (sent by a newer
 * server) is `undefined`, not an error: the event's kind is one this client
 * knows, so it stays a usable update, as a client from before edges sees every
 * edge event. A malformed `peer_id` on a known op is a decode error.
 */
function edgeFromWire(e: WireEdge): EdgeChange | undefined {
  if (e.op !== "link" && e.op !== "unlink") return undefined;
  let peerId: bigint;
  try {
    peerId = BigInt(e.peer_id);
  } catch {
    throw new RhypedbError("decode", `invalid edge peer id ${JSON.stringify(e.peer_id)}`);
  }
  return { op: e.op, field: e.field, peerType: e.peer_type, peerId };
}

function serverErrorFrom(payload: Buffer): RhypedbError {
  try {
    return new RhypedbError("server", decodeErrorPayload(payload));
  } catch {
    return new RhypedbError("server", payload.toString("utf8"));
  }
}

type Item = { ok: Notification } | { err: RhypedbError };
interface Waiter {
  resolve: (r: IteratorResult<Notification>) => void;
  reject: (e: unknown) => void;
}

/**
 * A live change-event subscription on a dedicated connection — an
 * `AsyncIterableIterator` of [`Notification`]s. Iterate with `for await`, or call
 * [`next`](AsyncSubscription#next) directly.
 *
 * A socket/framing error, an unexpected frame, or (with heartbeats) three
 * heartbeat intervals of silence (`heartbeat_timeout`) ends the stream, surfaced
 * once as a rejected `next()` then `{ done: true }`. A malformed *event payload* rejects
 * that one `next()` with a `decode` error but leaves the subscription live (the
 * framing is intact) — call `next()` again to continue. Breaking a `for await`
 * loop calls [`return`](AsyncSubscription#return), which closes the connection
 * (the server treats that as an implicit unsubscribe); for an acknowledged
 * teardown use [`unsubscribe`](AsyncSubscription#unsubscribe).
 */
export class AsyncSubscription implements AsyncIterableIterator<Notification> {
  readonly #socket: Socket;
  readonly #parser = new FrameParser();
  readonly #handle = 1; // one subscription per connection → a fixed handle suffices
  /** Client-side loop-breaker: drop Change events whose origin matches (the wire
   *  subscribe filter can't carry it — see SubscriptionFilter.excludeOrigin). */
  readonly #excludeOrigin?: bigint;
  #items: Item[] = [];
  #waiters: Waiter[] = [];
  #ended = false; // clean end: drain remaining items then yield done
  #terminated = false; // socket torn down; no more frames will arrive
  #fatal: RhypedbError | null = null; // a terminal error to surface exactly once
  #awaitingAck = true;
  #ackResolve!: () => void;
  #ackReject!: (e: unknown) => void;
  readonly #ackReady: Promise<void>;
  #unsub: { resolve: () => void; reject: (e: unknown) => void } | null = null;
  readonly #filter: SubscriptionFilter;
  /** The heartbeat interval asked for and not yet answered; cleared on an old server's rejection. */
  #heartbeatRequested: number | undefined;
  /** The interval the server granted in its ack, or `undefined` if it sends no heartbeats. */
  #heartbeatGranted: number | undefined;
  /** The liveness deadline timer, armed once the server grants an interval. */
  #deadlineTimer: ReturnType<typeof setTimeout> | null = null;
  /** `performance.now()` at the last received chunk. */
  #lastReceivedAt = 0;

  private constructor(socket: Socket, filter: SubscriptionFilter, heartbeatMs: number | undefined) {
    this.#socket = socket;
    this.#filter = filter;
    this.#heartbeatRequested = heartbeatMs;
    this.#excludeOrigin = filter.excludeOrigin;
    this.#ackReady = new Promise<void>((resolve, reject) => {
      this.#ackResolve = resolve;
      this.#ackReject = reject;
    });
    socket.on("data", (chunk: Buffer) => this.#onData(chunk));
    socket.on("error", (e: Error) => this.#terminate(new RhypedbError("io", e.message)));
    socket.on("close", () => this.#terminate(new RhypedbError("io", "subscription connection closed")));
    this.#sendSubscribe();
  }

  /** Dial a fresh connection and run the SUBSCRIBE handshake (crate-internal). */
  static async open(
    host: string,
    port: number,
    opts: SubscriptionConnectOptions,
    filter: SubscriptionFilter,
  ): Promise<AsyncSubscription> {
    const socket = await dialSocket(host, port, opts);
    const sub = new AsyncSubscription(socket, filter, opts.heartbeatMs);
    await sub.#ackReady; // rejects on RESP_ERROR / unexpected / socket error
    return sub;
  }

  /**
   * The heartbeat interval the server granted, in milliseconds, or `undefined`
   * when this subscription runs without heartbeats (none asked for, or a server
   * that predates them). With an interval, three intervals of silence end the
   * subscription with a `heartbeat_timeout` error.
   */
  get heartbeatIntervalMs(): number | undefined {
    return this.#heartbeatGranted;
  }

  [Symbol.asyncIterator](): AsyncIterableIterator<Notification> {
    return this;
  }

  /** Await the next [`Notification`]. See the class docs for error semantics. */
  next(): Promise<IteratorResult<Notification>> {
    if (this.#items.length > 0) {
      const item = this.#items.shift()!;
      return "ok" in item
        ? Promise.resolve({ value: item.ok, done: false })
        : Promise.reject(item.err); // non-terminal (malformed event) — stays live
    }
    if (this.#fatal) {
      const e = this.#fatal;
      this.#fatal = null;
      this.#ended = true;
      return Promise.reject(e);
    }
    if (this.#ended) return Promise.resolve({ value: undefined, done: true });
    return new Promise<IteratorResult<Notification>>((resolve, reject) => {
      this.#waiters.push({ resolve, reject });
    });
  }

  /** `for await` early-exit hook — closes the subscription. */
  return(): Promise<IteratorResult<Notification>> {
    this.close();
    return Promise.resolve({ value: undefined, done: true });
  }

  /**
   * Cleanly close: send `UNSUBSCRIBE`, then resolve once the server's `DONE` ack
   * arrives (events queued ahead of it are still delivered to the iterator).
   * Rejects if the connection fails first.
   */
  unsubscribe(): Promise<void> {
    if (this.#ended || this.#terminated) return Promise.resolve();
    return new Promise<void>((resolve, reject) => {
      this.#unsub = { resolve, reject };
      this.#socket.write(
        encodeFrame(this.#handle, Req.Unsubscribe, encodeUnsubscribePayload(this.#handle)),
        (err) => {
          if (err) this.#terminate(new RhypedbError("io", err.message));
        },
      );
    });
  }

  /** Hard-close the connection (the server treats it as an implicit unsubscribe). */
  close(): void {
    if (this.#terminated) return;
    this.#terminated = true;
    this.#ended = true;
    this.#clearDeadline();
    this.#fatal = null; // intentional close — don't surface a stale error
    if (this.#unsub) {
      this.#unsub.reject(new RhypedbError("closed", "subscription closed"));
      this.#unsub = null;
    }
    if (this.#awaitingAck) {
      this.#awaitingAck = false;
      this.#ackReject(new RhypedbError("closed", "subscription closed before ack"));
    }
    try {
      this.#socket.destroy();
    } catch {
      /* already gone */
    }
    this.#pump();
  }

  // --- internals ----------------------------------------------------------

  /** Send SUBSCRIBE (its req_id is the subscription handle), with the heartbeat request if one is pending. */
  #sendSubscribe(): void {
    const payload = encodeSubscribeFilter({
      typeName: this.#filter.typeName,
      objectId: this.#filter.objectId,
      kinds: this.#filter.kinds,
      heartbeatMs: this.#heartbeatRequested,
    });
    this.#socket.write(encodeFrame(this.#handle, Req.Subscribe, payload), (err) => {
      if (err) this.#terminate(new RhypedbError("io", err.message));
    });
  }

  #onData(chunk: Buffer): void {
    this.#lastReceivedAt = performance.now(); // any received byte proves the connection alive
    this.#parser.push(chunk);
    try {
      for (let frame = this.#parser.next(); frame !== null; frame = this.#parser.next()) {
        this.#classify(frame);
      }
    } catch (e) {
      this.#terminate(new RhypedbError("io", `framing error: ${(e as Error).message}`));
      return;
    }
    this.#pump();
  }

  #classify(frame: Frame): void {
    if (this.#terminated) return; // torn down — ignore any trailing frames in the batch
    // A connection-level liveness push: it has done its job by arriving (see
    // #onData). Never surfaced, whatever state the subscription is in.
    if (frame.kind === Resp.Heartbeat) return;
    if (this.#awaitingAck) {
      this.#awaitingAck = false;
      if (frame.kind === Resp.Subscribed) {
        let granted: number | undefined;
        try {
          granted = decodeSubscribedPayload(frame.payload);
        } catch (e) {
          this.#ackReject(new RhypedbError("decode", (e as Error).message));
          this.#endClean();
          return;
        }
        this.#heartbeatRequested = undefined;
        this.#heartbeatGranted = granted;
        if (granted !== undefined) this.#armDeadline();
        this.#ackResolve();
      } else if (frame.kind === Resp.Error) {
        const e = serverErrorFrom(frame.payload);
        if (this.#heartbeatRequested !== undefined && isLegacyHeartbeatRejection(e.message)) {
          // A server that predates heartbeats rejected the flag and registered
          // nothing: subscribe again, plainly, on the same connection.
          this.#heartbeatRequested = undefined;
          this.#awaitingAck = true;
          this.#sendSubscribe();
          return;
        }
        this.#ackReject(e);
        this.#endClean();
      } else {
        const e = new RhypedbError("unexpected_response", `expected SUBSCRIBED, got 0x${frame.kind.toString(16)}`);
        this.#ackReject(e);
        this.#endClean();
      }
      return;
    }
    switch (frame.kind) {
      case Resp.Event:
        try {
          const change = changeFromWire(decodeEventPayload(frame.payload));
          // Client-side loop-breaker: drop our OWN-origin events (the wire filter
          // can't carry excludeOrigin), matching the in-process hub + Rust client.
          if (this.#excludeOrigin !== undefined && change.origin === this.#excludeOrigin) break;
          this.#items.push({ ok: { type: "change", change } });
        } catch (e) {
          this.#items.push({ err: e instanceof RhypedbError ? e : new RhypedbError("decode", (e as Error).message) });
        }
        break;
      case Resp.SubLagged:
        this.#items.push({ ok: { type: "lagged" } });
        break;
      case Resp.Done:
        if (this.#unsub) {
          this.#unsub.resolve();
          this.#unsub = null;
          this.#endClean();
        } else {
          // A terminal frame tears the connection down (so the socket can't leak
          // and the process can exit); already-queued items still drain first.
          this.#terminate(new RhypedbError("unexpected_response", "unexpected DONE"));
        }
        break;
      case Resp.Error:
        this.#terminate(serverErrorFrom(frame.payload));
        break;
      default:
        this.#terminate(new RhypedbError("unexpected_response", `unexpected frame 0x${frame.kind.toString(16)}`));
    }
  }

  /** Satisfy waiting `next()` calls from the item queue / terminal state. */
  #pump(): void {
    while (this.#waiters.length > 0) {
      if (this.#items.length > 0) {
        const w = this.#waiters.shift()!;
        const item = this.#items.shift()!;
        if ("ok" in item) w.resolve({ value: item.ok, done: false });
        else w.reject(item.err);
      } else if (this.#fatal) {
        const w = this.#waiters.shift()!;
        const e = this.#fatal;
        this.#fatal = null;
        this.#ended = true;
        w.reject(e);
      } else if (this.#ended) {
        const w = this.#waiters.shift()!;
        w.resolve({ value: undefined, done: true });
      } else {
        break; // nothing to deliver yet — keep waiting
      }
    }
  }

  /**
   * Arm the liveness deadline: [`HEARTBEAT_MISSES`] granted intervals with no
   * bytes received end the subscription with `heartbeat_timeout`. Rather than
   * re-arming a timer per chunk, #onData stamps the arrival time and the timer
   * re-checks it when it fires. Each wait is capped at `setTimeout`'s maximum,
   * so an (out-of-spec) huge grant still waits its full deadline. The timer is
   * unref'd: the socket, not the deadline, is what keeps the process alive.
   */
  #armDeadline(): void {
    const deadlineMs = HEARTBEAT_MISSES * this.#heartbeatGranted!;
    this.#lastReceivedAt = performance.now();
    const check = (): void => {
      this.#deadlineTimer = null;
      if (this.#terminated) return;
      const silentMs = performance.now() - this.#lastReceivedAt;
      if (silentMs >= deadlineMs) {
        this.#terminate(
          new RhypedbError(
            "heartbeat_timeout",
            `no data from the server for ${Math.round(silentMs)} ms ` +
              `(${HEARTBEAT_MISSES} heartbeat intervals of ${this.#heartbeatGranted} ms): connection presumed dead`,
          ),
        );
        return;
      }
      schedule(deadlineMs - silentMs);
    };
    const schedule = (delayMs: number): void => {
      this.#deadlineTimer = setTimeout(check, Math.min(Math.ceil(delayMs), MAX_TIMER_DELAY_MS));
      this.#deadlineTimer.unref();
    };
    schedule(deadlineMs);
  }

  #clearDeadline(): void {
    if (this.#deadlineTimer !== null) {
      clearTimeout(this.#deadlineTimer);
      this.#deadlineTimer = null;
    }
  }

  /** A socket/framing failure: tear down, surface the error once, fail any waiters. */
  #terminate(err: RhypedbError): void {
    if (this.#terminated || this.#ended) return;
    this.#terminated = true;
    this.#clearDeadline();
    if (this.#unsub) {
      this.#unsub.reject(err);
      this.#unsub = null;
    }
    if (this.#awaitingAck) {
      this.#awaitingAck = false;
      this.#ackReject(err);
    }
    if (this.#fatal === null) this.#fatal = err;
    try {
      this.#socket.destroy();
    } catch {
      /* already gone */
    }
    this.#pump();
  }

  /** A clean end (server DONE / ack rejection): drain remaining items then done. */
  #endClean(): void {
    this.#ended = true;
    this.#terminated = true;
    this.#clearDeadline();
    try {
      this.#socket.destroy();
    } catch {
      /* already gone */
    }
    this.#pump();
  }
}
