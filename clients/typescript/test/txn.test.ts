//! Write transactions: the builder's JSON (matching the Rust `TxnOp` serde
//! form), the request and reply codecs (byte layout, matching
//! `rhypedb_wire::protocol::txn`), and `AsyncClient.transaction` / the query
//! path against a mock that records every request frame and answers from a
//! script.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, type Server } from "node:net";

import { AsyncClient } from "../src/client.ts";
import { RhypedbError } from "../src/errors.ts";
import { Query } from "../src/query.ts";
import {
  Transaction,
  decodeTransactionResult,
  encodeTransactionRequest,
  encodeTransactionResult,
  isLegacyTransactionRejection,
  transactionRequest,
} from "../src/txn.ts";
import {
  FrameParser,
  MAX_FRAME_PAYLOAD,
  Req,
  Resp,
  WireError,
  encodeErrorPayload,
  encodeFrame,
  encodeObject,
  type Frame,
} from "../src/wire.ts";

/** 2^53 + 1: lossless only as a bigint. */
const BIG = 9_007_199_254_740_993n;

const code = (e: unknown) => (e instanceof RhypedbError ? e.code : `not a RhypedbError: ${String(e)}`);

test("opcodes match the Rust protocol", () => {
  assert.equal(Req.Transaction, 0x0c);
  assert.equal(Resp.Transaction, 0x8d);
});

test("builder: every op form, placeholders, refs, guards ANDed, empty optionals omitted", () => {
  const tx = new Transaction();
  const m = tx.create("Message", { subject: "hi", step: 1, big: BIG, gone: undefined }).placeholder();
  tx.create("MessageContent", { body: "b" }).setRef("message", m);
  tx.create("Label");
  tx.update("Message", m, { step: 2 }).onlyIf(".step == 1").onlyIf(".subject == \"hi\"");
  tx.update("Message", 5, {}).setRef("parent", m);
  tx.delete("Message", BIG).onlyIf(".rev == 3");
  tx.link("Message", m, "Label", 7).field("labels").edgeFields({ weight: 0.5, tags: ["a", null] });
  tx.unlink("Message", 3n, "Label", m).field("labels").onlyIf(".open");
  assert.equal(tx.length, 8);
  assert.equal(m.op, 0);
  assert.equal(m.name, "p0");
  assert.deepEqual(JSON.parse(tx.opsJson()), [
    { op: "create", type: "Message", fields: { subject: "hi", step: 1, big: Number(BIG) }, as: "p0" },
    { op: "create", type: "MessageContent", fields: { body: "b" }, refs: { message: "p0" } },
    { op: "create", type: "Label" },
    {
      op: "update",
      type: "Message",
      id: { ref: "p0" },
      fields: { step: 2 },
      where: '(.step == 1) && (.subject == "hi")',
    },
    { op: "update", type: "Message", id: 5, refs: { parent: "p0" } },
    { op: "delete", type: "Message", id: BIG.toString(), where: ".rev == 3" },
    {
      op: "link",
      type: "Message",
      id: { ref: "p0" },
      field: "labels",
      target_type: "Label",
      target: 7,
      edge_fields: { weight: 0.5, tags: ["a", null] },
    },
    { op: "unlink", type: "Message", id: "3", field: "labels", target_type: "Label", target: { ref: "p0" }, where: ".open" },
  ]);
  // A bigint field value is an exact JSON integer, not a rounded float.
  assert.match(tx.opsJson(), /"big":9007199254740993[,}]/);
});

test("builder: values are snapshotted when recorded; toJSON is honored", () => {
  const tx = new Transaction();
  const fields: Record<string, unknown> = { n: 1, at: new Date(Date.UTC(2026, 0, 2)) };
  tx.create("T", fields);
  fields.n = 2;
  assert.deepEqual(JSON.parse(tx.opsJson()), [
    { op: "create", type: "T", fields: { n: 1, at: "2026-01-02T00:00:00.000Z" } },
  ]);
});

test("builder: refuses what has no JSON form, bad ids and foreign placeholders, before any I/O", () => {
  const tx = new Transaction();
  const cyclic: Record<string, unknown> = {};
  cyclic.self = cyclic;
  for (const bad of [
    () => tx.create("T", [] as unknown as Record<string, unknown>),
    () => tx.create("T", new Map() as unknown as Record<string, unknown>),
    () => tx.create("T", { f: () => 1 }),
    () => tx.create("T", { f: Number.NaN }),
    () => tx.create("T", { f: Infinity }),
    () => tx.create("T", { f: Symbol("x") }),
    () => tx.create("T", { f: Buffer.from("x") }),
    () => tx.create("T", { f: new Set([1]) }),
    () => tx.create("T", { f: cyclic }),
    () => tx.create(5 as unknown as string),
    () => tx.link("A", 1, "B", 2).edgeFields(null as unknown as Record<string, unknown>),
  ]) {
    assert.throws(bad, (e) => code(e) === "invalid_transaction");
  }
  // A shared (non-cyclic) object twice is fine.
  const shared = { a: 1 };
  tx.create("T", { x: shared, y: [shared, shared] });

  for (const id of [-1, 1.5, 2 ** 53, -1n, 1n << 64n]) {
    assert.throws(() => tx.delete("T", id), RangeError);
  }
  tx.delete("T", (1n << 64n) - 1n);

  const other = new Transaction();
  const foreign = other.create("Message").placeholder();
  assert.throws(() => tx.delete("Message", foreign), (e) => code(e) === "invalid_transaction");
  assert.throws(() => tx.create("C").setRef("m", foreign), (e) => code(e) === "invalid_transaction");
  assert.throws(() => tx.link("A", 1, "B", foreign), (e) => code(e) === "invalid_transaction");
  const forged = { op: 0, name: "p0" } as unknown as Parameters<Transaction["delete"]>[1];
  assert.throws(() => tx.delete("Message", forged), (e) => code(e) === "invalid_transaction");
});

test("request payload: [flags][origin?][ops JSON]", () => {
  const tx = new Transaction();
  tx.delete("T", 1);
  const json = Buffer.from('[{"op":"delete","type":"T","id":1}]', "utf8");
  for (const none of [null, undefined]) {
    assert.deepEqual(encodeTransactionRequest(tx, none), Buffer.concat([Buffer.from([0]), json]));
  }
  const tagged = encodeTransactionRequest(tx, BIG);
  assert.equal(tagged[0], 0x01);
  assert.equal(tagged.readBigUInt64BE(1), BIG);
  assert.deepEqual(tagged.subarray(9), json);
  assert.deepEqual(
    encodeTransactionRequest(tx, 5n).subarray(0, 9),
    Buffer.from([1, 0, 0, 0, 0, 0, 0, 0, 5]),
  );
  assert.throws(() => encodeTransactionRequest(tx, -1n), RangeError);
  // Non-ASCII text is UTF-8.
  const uni = new Transaction();
  uni.create("T", { s: "é" });
  assert.ok(encodeTransactionRequest(uni, null).includes(Buffer.from("é", "utf8")));
});

test("request over the frame cap is refused with transaction_too_large", () => {
  const tx = new Transaction();
  const big = "x".repeat(1 << 20);
  for (let i = 0; i < 17; i++) tx.create("Message", { subject: big });
  assert.throws(() => transactionRequest(tx, null), (e) => code(e) === "transaction_too_large");
  const fits = new Transaction();
  fits.create("Message", { subject: "x".repeat(MAX_FRAME_PAYLOAD - 100) });
  assert.ok(transactionRequest(fits, null).length <= MAX_FRAME_PAYLOAD);
});

const OBJ = encodeObject("Message", 41n, [["subject", { tag: "string", value: "hi" }]]);

/** A reply exercising every tag and both `has_object` and `existed` values. */
function sampleReply(): Buffer {
  return encodeTransactionResult(BIG, [
    { kind: "created", id: 41n, object: OBJ },
    { kind: "created", id: 42n, object: null },
    { kind: "updated", id: 41n, object: OBJ },
    { kind: "updated", id: 43n, object: null },
    { kind: "deleted" },
    { kind: "linked" },
    { kind: "unlinked", existed: true },
    { kind: "unlinked", existed: false },
  ]);
}

test("reply: byte layout and round trip", () => {
  const empty = encodeTransactionResult(7n, []);
  assert.deepEqual(empty, Buffer.from([0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0]));
  assert.deepEqual(decodeTransactionResult(empty).results, []);
  assert.deepEqual(
    encodeTransactionResult(1n, [{ kind: "unlinked", existed: true }, { kind: "deleted" }]).subarray(12),
    Buffer.from([0x05, 1, 0x03]),
  );

  const done = decodeTransactionResult(sampleReply());
  assert.equal(done.version, BIG);
  const msg = { typeName: "Message", id: 41n, fields: { subject: "hi" } };
  assert.deepEqual(done.results, [
    { kind: "created", id: 41n, object: msg },
    { kind: "created", id: 42n, object: null },
    { kind: "updated", id: 41n, object: msg },
    { kind: "updated", id: 43n, object: null },
    { kind: "deleted" },
    { kind: "linked" },
    { kind: "unlinked", existed: true },
    { kind: "unlinked", existed: false },
  ]);
  assert.deepEqual(done.objects(), [msg, msg]);
});

test("reply: strict — every truncation, unknown tag, bad flag, trailing bytes", () => {
  const full = sampleReply();
  for (let cut = 0; cut < full.length; cut++) {
    assert.throws(() => decodeTransactionResult(full.subarray(0, cut)), WireError, `cut at ${cut}`);
  }
  assert.throws(() => decodeTransactionResult(Buffer.concat([full, Buffer.from([0])])), /trailing bytes/);

  const one = (body: number[]) =>
    Buffer.concat([encodeTransactionResult(1n, []).subarray(0, 8), Buffer.from([0, 0, 0, 1, ...body])]);
  for (const tag of [0x00, 0x06, 0xff]) {
    assert.throws(() => decodeTransactionResult(one([tag])), /unknown tag/);
  }
  assert.throws(() => decodeTransactionResult(one([0x05, 2])), /bad flag byte 2/);
  assert.throws(() => decodeTransactionResult(one([0x01, 0, 0, 0, 0, 0, 0, 0, 1, 2])), /bad flag byte 2/);
  assert.throws(() => decodeTransactionResult(one([0x02, 0, 0, 0, 0, 0, 0, 0, 1, 0xff])), /bad flag byte 255/);
  // A count larger than what follows is a truncation, not a huge allocation.
  const lying = Buffer.from([0, 0, 0, 0, 0, 0, 0, 1, 0xff, 0xff, 0xff, 0xff, 0x03]);
  assert.throws(() => decodeTransactionResult(lying), /truncated/);
});

test("legacy-server rejection is recognized by its message", () => {
  assert.ok(isLegacyTransactionRejection("unknown request type 0x0c"));
  assert.ok(!isLegacyTransactionRejection("unknown request type 0x0b"));
  assert.ok(!isLegacyTransactionRejection("field `name` must be unique"));
});

/** A mock answering the n-th request frame with `replies[n]`, recording each frame. */
function startScripted(replies: Array<[number, Buffer]>): Promise<{ port: number; server: Server; frames: Frame[] }> {
  const frames: Frame[] = [];
  const server = createServer((sock) => {
    const parser = new FrameParser();
    sock.on("data", (chunk: Buffer) => {
      parser.push(chunk);
      for (let f = parser.next(); f !== null; f = parser.next()) {
        const [kind, payload] = replies[frames.length] ?? [Resp.Error, encodeErrorPayload("no script")];
        frames.push(f);
        sock.write(encodeFrame(f.reqId, kind, payload));
      }
    });
    sock.on("error", () => {});
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const a = server.address();
      if (a === null || typeof a === "string") throw new Error("no port");
      resolve({ port: a.port, server, frames });
    });
  });
}

test("transaction sends the frame and maps every reply; placeholders find their ids", async () => {
  const { port, server, frames } = await startScripted([
    [Resp.Transaction, sampleReply()],
    [Resp.Error, encodeErrorPayload("unknown request type 0x0c")],
    [Resp.Error, encodeErrorPayload("field `name` must be unique")],
    [Resp.Transaction, Buffer.from([1, 2, 3])],
    [Resp.Pong, Buffer.alloc(0)],
    [Resp.Transaction, encodeTransactionResult(3n, [{ kind: "deleted" }])],
  ]);
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const tx = new Transaction();
    const m = tx.create("Message", { subject: "hi" }).placeholder();
    const n = tx.create("Message").placeholder();
    tx.update("Message", m, { step: 2 });
    const done = await client.transaction(tx, { origin: BIG });
    assert.equal(done.version, BIG);
    assert.equal(done.createdId(m), 41n);
    assert.equal(done.created(m)?.fields.subject, "hi");
    assert.equal(done.createdId(n), 42n);
    assert.equal(done.created(n), undefined, "hidden by the read rules");
    const other = new Transaction();
    assert.throws(() => done.createdId(other.create("X").placeholder()), (e) => code(e) === "invalid_transaction");

    await assert.rejects(client.transaction(tx), (e) => code(e) === "transactions_unsupported");
    await assert.rejects(client.transaction(tx), (e) => code(e) === "server" && /unique/.test((e as Error).message));
    await assert.rejects(client.transaction(tx), (e) => code(e) === "decode");
    await assert.rejects(client.transaction(tx), (e) => code(e) === "unexpected_response");

    // Refused before any I/O: no frame is sent for it.
    const huge = new Transaction();
    for (let i = 0; i < 17; i++) huge.create("Message", { subject: "x".repeat(1 << 20) });
    await assert.rejects(client.transaction(huge), (e) => code(e) === "transaction_too_large");

    // None of those latched the connection.
    const del = new Transaction();
    del.delete("Message", 1);
    assert.equal((await client.transaction(del)).version, 3n);

    assert.equal(frames.length, 6);
    for (const f of frames) assert.equal(f.kind, Req.Transaction);
    assert.deepEqual(frames[0]!.payload, encodeTransactionRequest(tx, BIG));
    assert.deepEqual(frames[1]!.payload, encodeTransactionRequest(tx, null));
    assert.deepEqual(frames[5]!.payload, encodeTransactionRequest(del, undefined));
  } finally {
    client.close();
    server.close();
  }
});

test("a transaction { ... } query block's 0x8D reply decodes through the query path", async () => {
  const { port, server, frames } = await startScripted([
    [Resp.Transaction, sampleReply()],
    [Resp.Transaction, sampleReply()],
    [Resp.Transaction, Buffer.from([0])],
  ]);
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const text = 'transaction { Message.create({ subject: "hi" }) }';
    const result = await client.query(text);
    assert.ok(result.kind === "transaction");
    assert.equal(result.result.version, BIG);
    assert.equal(result.result.results.length, 8);
    // Typed fetch flattens to the objects the creates and updates return.
    const rows = await client.fetch(Query.raw<{ subject: string }>(text));
    assert.deepEqual(
      rows.map((r) => [r.id, r.data.subject]),
      [
        [41n, "hi"],
        [41n, "hi"],
      ],
    );
    await assert.rejects(client.query(text), (e) => code(e) === "decode");
    assert.deepEqual(
      frames.map((f) => f.kind),
      [Req.Query, Req.Query, Req.Query],
    );
  } finally {
    client.close();
    server.close();
  }
});

test("create (a write returning one object) takes a block that returns exactly one, and refuses one that returns several", async () => {
  const one = encodeTransactionResult(BIG, [
    { kind: "created", id: 41n, object: OBJ },
    { kind: "created", id: 42n, object: null },
    { kind: "linked" },
  ]);
  const { port, server } = await startScripted([
    [Resp.Transaction, one],
    [Resp.Transaction, sampleReply()],
  ]);
  const client = await AsyncClient.connect({ host: "127.0.0.1", port });
  try {
    const text = 'transaction { Message.create({ subject: "hi" }) }';
    const row = await client.create(Query.raw<{ subject: string }>(text));
    assert.deepEqual([row.id, row.data.subject], [41n, "hi"]);
    await assert.rejects(
      client.create(Query.raw<{ subject: string }>(text)),
      (e) => code(e) === "unexpected_shape",
    );
  } finally {
    client.close();
    server.close();
  }
});
