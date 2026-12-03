//! The asynchronous rhypedb client over a single persistent TCP connection.
//!
//! The binary protocol is strictly request/response on a (non-subscription)
//! connection and the server replies in request order, so requests are matched
//! to replies FIFO. Writes are ordered by the socket, so concurrent callers
//! pipeline safely. Any socket/framing error latches the connection closed
//! (fail-fast) rather than risk a mis-correlated reply — reconnect.

import { type Socket } from "node:net";

import { dialSocket } from "./dial.ts";
import { RhypedbError } from "./errors.ts";
import { decodeHeadVersionPayload } from "./head.ts";
import { decodePagePayload } from "./page.ts";
import { type Page, type Query, type Row } from "./query.ts";
import { type Origin, executeRequest, queryRequest } from "./origin.ts";
import { isValidHeartbeatRequest } from "./subscribe-wire.ts";
import {
  type Transaction,
  type TransactionResult,
  decodeTransactionResult,
  isLegacyTransactionRejection,
  transactionRequest,
} from "./txn.ts";
import { AsyncSubscription, type SubscriptionConnectOptions, type SubscriptionFilter } from "./subscription.ts";
import {
  FrameParser,
  MAX_FRAME_PAYLOAD,
  Req,
  Resp,
  encodeFrame,
  encodePreparePayload,
  encodeVectorBatchPayload,
  decodeObjectsPayload,
  decodeSinglePayload,
  decodePreparedPayload,
  decodeErrorPayload,
  type DecodedObject,
  type Frame,
  decodeRerankedPayload,
  decodeScoredPayload,
  type ScoredObject,
} from "./wire.ts";

/** Connection options. */
export interface ClientOptions {
  /**
   * Bound on each TCP connect (the client's own and every subscription's), in
   * milliseconds. Omit for no bound.
   */
  connectTimeoutMs?: number;
  /**
   * TCP keepalive on every socket the client opens (its request connection and
   * each subscription connection): the OS probes a connection idle for this
   * many milliseconds, so a peer that vanished without a FIN or RST is
   * eventually reported as a socket error. Applied with Node's
   * `socket.setKeepAlive(true, delay)`, which works in whole seconds (a value
   * under 1000 behaves like `0`, the OS's own idle time). Probe interval and
   * count stay the OS's. Omitted or `null` leaves keepalive off (the OS
   * default), matching the Rust client's `ClientConfig::keepalive`. A
   * non-negative integer, otherwise `connect` throws a `RangeError`.
   */
  keepAliveInitialDelayMs?: number | null;
  /**
   * The heartbeat interval each subscription asks the server for, in
   * milliseconds. The server clamps it to 100..=600 000 and pushes a heartbeat
   * frame every granted interval; a subscription that then hears nothing for
   * three intervals ends with a `heartbeat_timeout` error instead of waiting
   * forever on a half-open connection. A server that predates heartbeats is
   * detected and the subscription runs without them (see
   * [`AsyncSubscription#heartbeatIntervalMs`]). Default `30_000`; `null`
   * subscribes without heartbeats. An integer in 1..=2^32-1, otherwise
   * `connect` throws a `RangeError`.
   */
  subscriptionHeartbeatMs?: number | null;
}

/** Default for [`ClientOptions.subscriptionHeartbeatMs`]. */
const DEFAULT_SUBSCRIPTION_HEARTBEAT_MS = 30_000;

/**
 * Fill in defaults and validate [`ClientOptions`] into the settings every
 * connection of the client uses. Throws `RangeError` for an invalid value.
 */
function resolveOptions(opts: ClientOptions): SubscriptionConnectOptions {
  const keepAlive = opts.keepAliveInitialDelayMs ?? null;
  if (keepAlive !== null && !(Number.isSafeInteger(keepAlive) && keepAlive >= 0)) {
    throw new RangeError(`keepAliveInitialDelayMs must be a non-negative integer or null, got ${keepAlive}`);
  }
  const heartbeat =
    opts.subscriptionHeartbeatMs === undefined ? DEFAULT_SUBSCRIPTION_HEARTBEAT_MS : opts.subscriptionHeartbeatMs;
  if (heartbeat !== null && !isValidHeartbeatRequest(heartbeat)) {
    throw new RangeError(`subscriptionHeartbeatMs must be an integer in 1..=4294967295 or null, got ${heartbeat}`);
  }
  return {
    connectTimeoutMs: opts.connectTimeoutMs,
    keepAliveInitialDelayMs: keepAlive,
    heartbeatMs: heartbeat ?? undefined,
  };
}

/** The decoded result of a query, before typing. */
export type QueryResult =
  | { kind: "objects"; objects: DecodedObject[] }
  /** A ranked list (`.matches` / `.similar`): rows in rank order, each with its score. */
  | { kind: "scored"; rows: ScoredObject[] }
  /** One page of an ordered query (`.order_by`), with the next page's cursor (`null` = last page). */
  | { kind: "page"; objects: DecodedObject[]; nextCursor: string | null }
  | { kind: "single"; object: DecodedObject }
  /** A `transaction { ... }` block: its commit version and per-operation results. */
  | { kind: "transaction"; result: TransactionResult }
  | { kind: "done" };

/** Options for [`AsyncClient#transaction`]. */
export interface TransactionOptions {
  /**
   * A write origin stamped on every change event the transaction produces
   * (see the write-origin methods). `null`/`undefined` = untagged.
   */
  origin?: Origin;
}

interface Pending {
  resolve: (frame: Frame) => void;
  reject: (err: RhypedbError) => void;
}

/** Process-wide source of per-client brands for [`Prepared`] statements. */
let nextClientId = 1;

/**
 * A statement prepared on an [`AsyncClient`]'s connection (see
 * [`prepare`](AsyncClient#prepare)). The server parses + caches the query once
 * and hands back this handle; re-running it via the `*Prepared` methods re-runs
 * it with no re-parse and without re-sending the query text. There are no bind
 * parameters — a prepared statement is a *fixed* query.
 *
 * Statement ids are scoped to the connection that created them. A `Prepared` is
 * branded with its issuing client, so using it on a *different* client is
 * rejected with a `foreign_statement` error (before any I/O) rather than running
 * that client's unrelated statement of the same id.
 */
export class Prepared<T> {
  readonly stmtId: bigint;
  readonly clientId: number;
  /** @internal — created by [`AsyncClient.prepare`]; do not construct directly. */
  constructor(stmtId: bigint, clientId: number) {
    this.stmtId = stmtId;
    this.clientId = clientId;
  }
  declare private readonly _row: (x: T) => void;
}

/** Parse a `"host:port"` string or `{ host, port }` into connect options. */
function parseAddr(addr: string | { host: string; port: number }): { host: string; port: number } {
  if (typeof addr !== "string") return addr;
  // Bracketed IPv6 literal: `[::1]:4201`. Split on the `]:` so the colons inside
  // the address aren't mistaken for the port separator.
  let host: string;
  let portStr: string;
  if (addr.startsWith("[")) {
    const end = addr.indexOf("]:");
    if (end < 0) throw new RhypedbError("connect", `invalid IPv6 address ${JSON.stringify(addr)} (want [host]:port)`);
    host = addr.slice(1, end);
    portStr = addr.slice(end + 2);
  } else {
    const i = addr.lastIndexOf(":");
    if (i < 0) throw new RhypedbError("connect", `invalid address ${JSON.stringify(addr)} (want host:port)`);
    host = addr.slice(0, i) || "127.0.0.1";
    portStr = addr.slice(i + 1);
  }
  const port = Number(portStr);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new RhypedbError("connect", `invalid port in ${JSON.stringify(addr)}`);
  }
  return { host, port };
}

/**
 * A connected rhypedb client. Construct with [`connect`](AsyncClient.connect).
 * Safe to share and call concurrently — calls pipeline on the one connection.
 */
export class AsyncClient {
  readonly #socket: Socket;
  readonly #parser = new FrameParser();
  readonly #clientId = nextClientId++;
  readonly #peerHost: string;
  readonly #peerPort: number;
  /** Settings for each subscription connection (and the dial of this one). */
  readonly #subOpts: SubscriptionConnectOptions;
  #pending: Pending[] = [];
  #dead = false;
  #nextReqId = 1;

  private constructor(socket: Socket, peerHost: string, peerPort: number, subOpts: SubscriptionConnectOptions) {
    this.#socket = socket;
    this.#peerHost = peerHost;
    this.#peerPort = peerPort;
    this.#subOpts = subOpts;
    socket.on("data", (chunk: Buffer) => this.#onData(chunk));
    socket.on("error", (e: Error) => this.#fail(new RhypedbError("io", e.message)));
    socket.on("close", () => {
      // A close while requests are in flight (or unexpectedly) is an I/O failure;
      // an intentional `close()` has already drained `#pending`.
      this.#fail(new RhypedbError("io", "connection closed by peer"));
    });
  }

  /** Connect to a rhypedb server's binary TCP port (`"host:port"`). */
  static async connect(
    addr: string | { host: string; port: number },
    opts: ClientOptions = {},
  ): Promise<AsyncClient> {
    const { host, port } = parseAddr(addr);
    const resolved = resolveOptions(opts);
    const socket = await dialSocket(host, port, resolved);
    // Prefer the RESOLVED peer address for subscription dials, so a subscription
    // hits the same server even if `host` was a multi-record DNS name.
    const peerHost = socket.remoteAddress ?? host;
    const peerPort = socket.remotePort ?? port;
    return new AsyncClient(socket, peerHost, peerPort, resolved);
  }

  // --- request/response surface ------------------------------------------

  /** Liveness check: `PING` → `PONG`. */
  async ping(): Promise<void> {
    const frame = await this.#roundTrip(Req.Ping, Buffer.alloc(0));
    if (frame.kind === Resp.Pong) return;
    if (frame.kind === Resp.Error) throw serverError(frame.payload);
    throw unexpected(frame.kind);
  }

  /**
   * The database's latest committed version (the "head"): the number every
   * change event carries as `version`. Subscribe first, then read the head
   * `h`, then read state: those reads reflect every commit `<= h`, so apply
   * only the events whose `version > h`. Events from concurrent commits can
   * arrive out of version order: keep the highest `version` applied per object.
   *
   * The server guarantees that a write whose reply has arrived is at or below
   * any head read sent afterwards, that the head never goes back, and that a
   * query sent after a head read of `h` observes every commit `<= h` (the
   * full-text index and vector embeddings, derived after a commit becomes
   * visible, can briefly trail a commit that was still in flight). A server
   * that predates this request rejects it with a `server` error.
   */
  async headVersion(): Promise<bigint> {
    const frame = await this.#roundTrip(Req.HeadVersion, Buffer.alloc(0));
    if (frame.kind === Resp.HeadVersion) return decode(() => decodeHeadVersionPayload(frame.payload));
    if (frame.kind === Resp.Error) throw serverError(frame.payload);
    throw unexpected(frame.kind);
  }

  /** Run a raw query string, returning the untyped [`QueryResult`]. */
  async query(query: string): Promise<QueryResult> {
    return this.#runQuery(query, null);
  }

  /** Run a typed [`Query`] and materialize every row into `T`. */
  async fetch<T>(query: Query<T>): Promise<Row<T>[]> {
    return flattenRows<T>(await this.query(query.text));
  }

  /** Run a typed [`Query`] and return the first row, if any. */
  async fetchOne<T>(query: Query<T>): Promise<Row<T> | null> {
    const rows = await this.fetch(query);
    return rows.length > 0 ? rows[0]! : null;
  }

  /**
   * Run an ordered [`Query`] (one with [`orderBy`](Query#orderBy)) and return
   * one page of it with the next page's cursor. Any other result shape throws
   * `unexpected_shape`.
   */
  async fetchPage<T>(query: Query<T>): Promise<Page<T>> {
    const result = await this.query(query.text);
    if (result.kind !== "page") {
      throw new RhypedbError("unexpected_shape", `expected a page, got ${result.kind}`);
    }
    return { rows: result.objects.map((o) => objectToRow<T>(o)), nextCursor: result.nextCursor };
  }


  /**
   * Run a typed write that returns the affected object (`create`/`update`, or a
   * `transaction { ... }` block whose creates and updates return exactly one).
   */
  async create<T>(query: Query<T>): Promise<Row<T>> {
    return singleRow<T>(await this.query(query.text));
  }

  /** Run a query for its effect, returning the untyped result shape. */
  execute<T>(query: Query<T>): Promise<QueryResult> {
    return this.query(query.text);
  }

  /**
   * Prepare a typed [`Query`] for repeated execution on this connection. The
   * server parses + caches it and returns a [`Prepared`] handle; run it with the
   * `*Prepared` methods (no re-parse, no re-sent text). Valid until this client
   * is closed.
   */
  async prepare<T>(query: Query<T>): Promise<Prepared<T>> {
    const frame = await this.#roundTrip(Req.Prepare, encodePreparePayload(query.text));
    if (frame.kind === Resp.Prepared) {
      return new Prepared<T>(decode(() => decodePreparedPayload(frame.payload)), this.#clientId);
    }
    if (frame.kind === Resp.Error) throw serverError(frame.payload);
    throw unexpected(frame.kind);
  }

  /** Run a [`Prepared`] statement, returning the untyped [`QueryResult`]. */
  async executePrepared<T>(stmt: Prepared<T>): Promise<QueryResult> {
    return this.#runPrepared(stmt, null);
  }

  /** Run a [`Prepared`] statement and materialize every row into `T`. */
  async fetchPrepared<T>(stmt: Prepared<T>): Promise<Row<T>[]> {
    return flattenRows<T>(await this.executePrepared(stmt));
  }

  /** Run a [`Prepared`] statement and return the first row, if any. */
  async fetchOnePrepared<T>(stmt: Prepared<T>): Promise<Row<T> | null> {
    const rows = await this.fetchPrepared(stmt);
    return rows.length > 0 ? rows[0]! : null;
  }

  /** Run a [`Prepared`] write that returns the affected object. */
  async createPrepared<T>(stmt: Prepared<T>): Promise<Row<T>> {
    return singleRow<T>(await this.executePrepared(stmt));
  }

  /**
   * Bulk-load precomputed vectors into one `Vector` field. `rows` is `[id,
   * vector]` pairs; the server validates and applies the whole batch atomically
   * (returns the row count). One frame per call — throws a `batch_too_large`
   * error (before any write) if the encoded batch would exceed the protocol
   * frame cap; split it across calls (each call is its own atomic batch).
   */
  async ingestVectors(
    typeName: string,
    fieldName: string,
    rows: ReadonlyArray<readonly [bigint, ArrayLike<number>]>,
  ): Promise<number> {
    const payload = encodeVectorBatchPayload(typeName, fieldName, rows);
    if (payload.length > MAX_FRAME_PAYLOAD) {
      throw new RhypedbError(
        "batch_too_large",
        `vector batch too large: ${rows.length} rows encode to ${payload.length} bytes (frame cap ${MAX_FRAME_PAYLOAD})`,
      );
    }
    const frame = await this.#roundTrip(Req.VectorBatch, payload);
    if (frame.kind === Resp.Done) return rows.length;
    if (frame.kind === Resp.Error) throw serverError(frame.payload);
    throw unexpected(frame.kind);
  }

  /**
   * Open a change-event [`AsyncSubscription`] on a **dedicated** connection to
   * the same server (independent of this client's query connection — the server
   * makes a subscribed connection reject queries). It is an async iterable of
   * [`Notification`](./subscription.ts)s; reconcile a `lagged` notification by
   * re-querying with this client. The subscription dials the resolved peer the
   * client connected to and honors the configured `connectTimeoutMs`,
   * `keepAliveInitialDelayMs` and `subscriptionHeartbeatMs`.
   */
  subscribe(filter: SubscriptionFilter): Promise<AsyncSubscription> {
    return AsyncSubscription.open(this.#peerHost, this.#peerPort, this.#subOpts, filter);
  }

  /**
   * Commit `tx` atomically: every operation or none, at one commit version,
   * with one change event per changed object (see `txn.ts`). If any
   * operation fails (a unique field taken, an object missing, a guard that
   * does not hold, a rules denial) nothing is applied and this rejects with
   * a `server` error. Rejects before any I/O with `transaction_too_large`
   * past the frame cap, and with `transactions_unsupported` when the server
   * predates transactions.
   */
  async transaction(tx: Transaction, opts: TransactionOptions = {}): Promise<TransactionResult> {
    const frame = await this.#roundTrip(Req.Transaction, transactionRequest(tx, opts.origin));
    if (frame.kind === Resp.Transaction) return decode(() => decodeTransactionResult(frame.payload, tx));
    if (frame.kind === Resp.Error) {
      const err = serverError(frame.payload);
      if (isLegacyTransactionRejection(err.message)) {
        throw new RhypedbError(
          "transactions_unsupported",
          `the server predates write transactions (it answered: ${err.message})`,
        );
      }
      throw err;
    }
    throw unexpected(frame.kind);
  }

  // --- write origins ------------------------------------------------------
  //
  // Each `*WithOrigin` method is its untagged namesake with a write origin: an
  // opaque u64 (a `bigint`) the server stamps on every change event the
  // statement's writes produce — creates, updates and deletes, cascades
  // included (links/unlinks produce no events). Subscribe with
  // `SubscriptionFilter.excludingOrigin(origin)` to skip your own writes. It is
  // a loop-breaker tag, NOT an identity. `null`/`undefined` = untagged (the
  // plain frame). Chosen per call, so one connection serves tagged and untagged
  // writers. A server that predates origins rejects a tagged call with a
  // `server` error ("unknown request type"). An origin outside u64 rejects
  // with a `RangeError` before any I/O.

  /** [`query`](AsyncClient#query) with a write origin. */
  queryWithOrigin(query: string, origin: Origin): Promise<QueryResult> {
    return this.#runQuery(query, origin);
  }

  /** [`fetch`](AsyncClient#fetch) with a write origin. */
  async fetchWithOrigin<T>(query: Query<T>, origin: Origin): Promise<Row<T>[]> {
    return flattenRows<T>(await this.#runQuery(query.text, origin));
  }

  /** [`create`](AsyncClient#create) with a write origin. */
  async createWithOrigin<T>(query: Query<T>, origin: Origin): Promise<Row<T>> {
    return singleRow<T>(await this.#runQuery(query.text, origin));
  }

  /** [`execute`](AsyncClient#execute) with a write origin. */
  executeWithOrigin<T>(query: Query<T>, origin: Origin): Promise<QueryResult> {
    return this.#runQuery(query.text, origin);
  }

  /** [`executePrepared`](AsyncClient#executePrepared) with a write origin. */
  executePreparedWithOrigin<T>(stmt: Prepared<T>, origin: Origin): Promise<QueryResult> {
    return this.#runPrepared(stmt, origin);
  }

  /** [`fetchPrepared`](AsyncClient#fetchPrepared) with a write origin. */
  async fetchPreparedWithOrigin<T>(stmt: Prepared<T>, origin: Origin): Promise<Row<T>[]> {
    return flattenRows<T>(await this.#runPrepared(stmt, origin));
  }

  /** [`createPrepared`](AsyncClient#createPrepared) with a write origin. */
  async createPreparedWithOrigin<T>(stmt: Prepared<T>, origin: Origin): Promise<Row<T>> {
    return singleRow<T>(await this.#runPrepared(stmt, origin));
  }

  /** Run a query, tagged with `origin` when there is one. */
  async #runQuery(query: string, origin: Origin): Promise<QueryResult> {
    const [kind, payload] = queryRequest(query, origin);
    return decodeQueryFrame(await this.#roundTrip(kind, payload));
  }

  /**
   * Verify a [`Prepared`] belongs to this client (before any I/O), then run it,
   * tagged with `origin` when there is one.
   */
  async #runPrepared<T>(stmt: Prepared<T>, origin: Origin): Promise<QueryResult> {
    if (stmt.clientId !== this.#clientId) {
      throw new RhypedbError(
        "foreign_statement",
        "prepared statement belongs to a different client; prepare it on this client first",
      );
    }
    const [kind, payload] = executeRequest(stmt.stmtId, origin);
    return decodeQueryFrame(await this.#roundTrip(kind, payload));
  }

  /** Close the connection. In-flight requests reject with a closed error. */
  close(): void {
    this.#fail(new RhypedbError("closed", "connection closed by client"));
  }

  // --- internals ----------------------------------------------------------

  #onData(chunk: Buffer): void {
    this.#parser.push(chunk);
    try {
      for (let frame = this.#parser.next(); frame !== null; frame = this.#parser.next()) {
        const pending = this.#pending.shift();
        // A non-subscription connection never receives an unsolicited frame; if
        // one arrives with nothing pending, the stream is desynced — fail fast.
        if (pending === undefined) {
          this.#fail(new RhypedbError("io", "unsolicited frame with no pending request"));
          return;
        }
        pending.resolve(frame);
      }
    } catch (e) {
      // A framing error (bad length) desyncs the stream irrecoverably → latch.
      this.#fail(new RhypedbError("io", `framing error: ${(e as Error).message}`));
    }
  }

  #fail(err: RhypedbError): void {
    if (this.#dead) return;
    this.#dead = true;
    const pending = this.#pending;
    this.#pending = [];
    for (const p of pending) p.reject(err);
    this.#socket.destroy();
  }

  #roundTrip(kind: number, payload: Buffer): Promise<Frame> {
    if (this.#dead) {
      return Promise.reject(
        new RhypedbError("closed", "connection is closed; reconnect"),
      );
    }
    const reqId = this.#nextReqId;
    this.#nextReqId = (this.#nextReqId + 1) >>> 0; // wrap as u32
    return new Promise<Frame>((resolve, reject) => {
      this.#pending.push({ resolve, reject });
      this.#socket.write(encodeFrame(reqId, kind, payload), (err) => {
        if (err) this.#fail(new RhypedbError("io", err.message));
      });
    });
  }
}

/** Map a query/execute reply frame to a [`QueryResult`] or throw. */
function decodeQueryFrame(frame: Frame): QueryResult {
  switch (frame.kind) {
    case Resp.Objects:
      return { kind: "objects", objects: decode(() => decodeObjectsPayload(frame.payload)) };
    case Resp.Scored:
      return { kind: "scored", rows: decode(() => decodeScoredPayload(frame.payload)) };
    case Resp.Reranked:
      return { kind: "scored", rows: decode(() => decodeRerankedPayload(frame.payload)) };
    case Resp.Page:
      return { kind: "page", ...decode(() => decodePagePayload(frame.payload)) };
    case Resp.Single:
      return { kind: "single", object: decode(() => decodeSinglePayload(frame.payload)) };
    case Resp.Transaction:
      return { kind: "transaction", result: decode(() => decodeTransactionResult(frame.payload)) };
    case Resp.Done:
      return { kind: "done" };
    case Resp.Error:
      throw serverError(frame.payload);
    default:
      throw unexpected(frame.kind);
  }
}

/** Wrap a decode so a malformed (but framed) payload surfaces as `decode`. */
function decode<T>(f: () => T): T {
  try {
    return f();
  } catch (e) {
    throw new RhypedbError("decode", (e as Error).message);
  }
}

function objectToRow<T>(obj: DecodedObject, score?: number, rerankScore?: number): Row<T> {
  const row: Row<T> = { id: obj.id, data: obj.fields as unknown as T };
  if (score !== undefined) row.score = score;
  if (rerankScore !== undefined) row.rerankScore = rerankScore;
  return row;
}

/**
 * `objects`/`page` → rows; `scored` → rows with `score`; `single` → one row;
 * `transaction` → the objects its creates and updates return; `done` → empty.
 */
function flattenRows<T>(result: QueryResult): Row<T>[] {
  switch (result.kind) {
    case "objects":
    case "page":
      return result.objects.map((o) => objectToRow<T>(o));
    case "scored":
      return result.rows.map((r) => objectToRow<T>(r.object, r.score, r.rerankScore));
    case "single":
      return [objectToRow<T>(result.object)];
    case "transaction":
      return result.result.objects().map((o) => objectToRow<T>(o));
    case "done":
      return [];
  }
}

/** A result that must be exactly one object (the `create`/`update` shape). */
function singleRow<T>(result: QueryResult): Row<T> {
  if (result.kind === "single") return objectToRow<T>(result.object);
  if (result.kind === "objects" && result.objects.length === 1) {
    return objectToRow<T>(result.objects[0]!);
  }
  if (result.kind === "scored" && result.rows.length === 1) {
    return objectToRow<T>(result.rows[0]!.object, result.rows[0]!.score, result.rows[0]!.rerankScore);
  }
  if (result.kind === "transaction") {
    const objects = result.result.objects();
    if (objects.length === 1) return objectToRow<T>(objects[0]!);
  }
  throw new RhypedbError("unexpected_shape", `expected a single object, got ${result.kind}`);
}

function serverError(payload: Buffer): RhypedbError {
  try {
    return new RhypedbError("server", decodeErrorPayload(payload));
  } catch {
    return new RhypedbError("server", payload.toString("utf8"));
  }
}

function unexpected(kind: number): RhypedbError {
  return new RhypedbError("unexpected_response", `unexpected response frame kind 0x${kind.toString(16)}`);
}
