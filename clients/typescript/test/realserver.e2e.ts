//! Real-server end-to-end: spawn an actual rhypedb server binary and drive the
//! TypeScript client against it over a real TCP socket. This is the definitive
//! proof that the TS wire codec is byte-faithful to the server — the mock-server
//! tests share our own codec, but this talks to the real engine.
//!
//! Opt-in (it needs the compiled server): set RHYPEDB_SERVER_BIN to the binary
//! path. Build a no-ONNX server with:
//!   cargo build -p rhypedb-server --no-default-features --bin rhypedb-server
//! then run:
//!   RHYPEDB_SERVER_BIN=../../target/debug/rhypedb-server node --test test/realserver.e2e.ts
//! Without the env var the suite is skipped (so a TS-only CI stays green).

import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "node:net";

import { AsyncClient } from "../src/client.ts";
import { RhypedbError } from "../src/errors.ts";
import { Query } from "../src/query.ts";
import { SubscriptionFilter, type Notification } from "../src/subscription.ts";
import { Transaction } from "../src/txn.ts";

const BIN = process.env.RHYPEDB_SERVER_BIN;

interface User {
  name: string | null;
  age: number | null;
  active: boolean | null;
}

interface Doc {
  label: string | null;
}

const SCHEMA = `type User {
  name: String @unique
  age: u32 @indexed
  active: Bool
}
type Doc {
  label: String
  embedding: Vector<4>
}
`;

/** Ask the OS for a free TCP port (small TOCTOU window, fine for a local test). */
function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const a = s.address();
      if (a === null || typeof a === "string") return reject(new Error("no port"));
      const p = a.port;
      s.close(() => resolve(p));
    });
    s.on("error", reject);
  });
}

/** Connect with retries while the freshly-spawned server is still binding. */
async function connectWithRetry(port: number, deadlineMs: number): Promise<AsyncClient> {
  const start = Date.now();
  let lastErr: unknown;
  while (Date.now() - start < deadlineMs) {
    try {
      return await AsyncClient.connect({ host: "127.0.0.1", port }, { connectTimeoutMs: 500 });
    } catch (e) {
      lastErr = e;
      await new Promise((r) => setTimeout(r, 50));
    }
  }
  throw lastErr ?? new Error("server did not come up");
}

/**
 * Spawn the server binary on a fresh data dir with `schema`, connect, and run
 * `body`; a failure carries the server's log. The server is killed and its
 * dir removed afterwards.
 */
async function withServer(schema: string, body: (client: AsyncClient) => Promise<void>): Promise<void> {
  const dir = mkdtempSync(join(tmpdir(), "rhypedb-ts-e2e-"));
  const schemaPath = join(dir, "schema.rhype");
  writeFileSync(schemaPath, schema);
  const httpPort = await freePort();
  const tcpPort = await freePort();

  const server: ChildProcess = spawn(
    BIN!,
    [
      "--schema", schemaPath,
      "--data-dir", join(dir, "data"),
      "--listen", `127.0.0.1:${httpPort}`,
      "--tcp-listen", `127.0.0.1:${tcpPort}`,
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );
  let serverLog = "";
  server.stdout?.on("data", (b: Buffer) => (serverLog += b.toString()));
  server.stderr?.on("data", (b: Buffer) => (serverLog += b.toString()));

  let client: AsyncClient | null = null;
  try {
    client = await connectWithRetry(tcpPort, 15_000);
    await body(client);
  } catch (e) {
    throw new Error(`${(e as Error).message}\n--- server log ---\n${serverLog}`);
  } finally {
    client?.close();
    server.kill("SIGKILL");
    rmSync(dir, { recursive: true, force: true });
  }
}

const SKIP = BIN ? false : "set RHYPEDB_SERVER_BIN to run the real-server E2E";

test("TS client drives a real rhypedb server over a socket", { skip: SKIP }, () =>
  withServer(SCHEMA, async (client) => {
    // --- liveness ---
    await client.ping();

    // --- typed create + read-back (proves create-literal + binary decode agree) ---
    const ada = await client.create(
      Query.raw<User>('User.create({ name: "Ada", age: 30, active: true })'),
    );
    assert.equal(ada.data.name, "Ada");
    assert.equal(ada.data.age, 30);
    assert.equal(ada.data.active, true);
    assert.equal(typeof ada.id, "bigint");

    await client.create(Query.raw<User>('User.create({ name: "Bob", age: 20, active: false })'));

    // --- typed fetch (list) ---
    const all = await client.fetch(Query.all<User>("User"));
    assert.equal(all.length, 2);

    // --- indexed filter ---
    const adult = await client.fetchOne(Query.all<User>("User").filter(".age > 25"));
    assert.equal(adult?.data.name, "Ada");

    // --- get by id (round-trips the bigint id) ---
    const got = await client.fetchOne(Query.get<User>("User", ada.id));
    assert.equal(got?.id, ada.id);
    assert.equal(got?.data.name, "Ada");

    // --- prepared statements against the real server ---
    const allUsers = await client.prepare(Query.all<User>("User"));
    assert.equal((await client.fetchPrepared(allUsers)).length, 2);
    assert.equal((await client.fetchPrepared(allUsers)).length, 2); // re-runs
    const getAda = await client.prepare(Query.get<User>("User", ada.id));
    assert.equal((await client.fetchOnePrepared(getAda))?.data.name, "Ada");

    // --- BYO-vector ingest + similarity search ---
    const d1 = await client.create(Query.raw<Doc>('Doc.create({ label: "d1" })'));
    const d2 = await client.create(Query.raw<Doc>('Doc.create({ label: "d2" })'));
    assert.equal(await client.ingestVectors("Doc", "embedding", [[d1.id, [1, 0, 0, 0]]]), 1);
    assert.equal(await client.ingestVectors("Doc", "embedding", [[d2.id, [0, 1, 0, 0]]]), 1);
    const hits = await client.fetch(
      Query.raw<Doc>("Doc.similar(.embedding, [1.0, 0.0, 0.0, 0.0], k: 1)"),
    );
    assert.equal(hits.length, 1);
    assert.equal(hits[0]!.id, d1.id, "nearest to [1,0,0,0] must be d1");

    // --- raw update, then confirm ---
    await client.execute(Query.raw<User>(`User.get(${ada.id}).update({ age: 31 })`));
    const updated = await client.fetchOne(Query.get<User>("User", ada.id));
    assert.equal(updated?.data.age, 31);

    // --- delete, then confirm it's gone ---
    await client.execute(Query.raw<User>(`User.get(${ada.id}).delete()`));
    const remaining = await client.fetch(Query.all<User>("User"));
    assert.equal(remaining.length, 1);
    assert.ok(remaining.every((r) => r.id !== ada.id));

    // --- live subscription over a dedicated connection: Create/Update/Delete ---
    const sub = await client.subscribe(SubscriptionFilter.forType("User"));
    try {
      const carol = await client.create(
        Query.raw<User>('User.create({ name: "Carol", age: 40, active: true })'),
      );
      const created = (await sub.next()).value as Notification;
      assert.ok(created.type === "change");
      assert.equal(created.change.kind, "create");
      assert.equal(created.change.id, carol.id);
      assert.equal(created.change.fields?.name, "Carol");

      await client.execute(Query.raw<User>(`User.get(${carol.id}).update({ age: 41 })`));
      const updated = (await sub.next()).value as Notification;
      assert.ok(updated.type === "change");
      assert.equal(updated.change.kind, "update");
      assert.equal(updated.change.id, carol.id);

      await client.execute(Query.raw<User>(`User.get(${carol.id}).delete()`));
      const deleted = (await sub.next()).value as Notification;
      assert.ok(deleted.type === "change");
      assert.equal(deleted.change.kind, "delete");
      assert.equal(deleted.change.id, carol.id);

      // --- head version: at or above every acknowledged write's event version ---
      const head = await client.headVersion();
      assert.equal(typeof head, "bigint");
      assert.ok(head >= deleted.change.version, `head ${head} below the delete at ${deleted.change.version}`);
      assert.ok(deleted.change.version > created.change.version);

      await sub.unsubscribe();
    } finally {
      sub.close();
    }

    // --- write origins: a tagged write carries its origin to subscribers; an
    // excludingOrigin subscriber skips it and sees only the untagged sentinel ---
    const ORIGIN = 9_007_199_254_740_993n; // 2^53 + 1
    const everyone = await client.subscribe(SubscriptionFilter.forType("User"));
    const others = await client.subscribe(SubscriptionFilter.forType("User").excludingOrigin(ORIGIN));
    try {
      const dan = await client.createWithOrigin(
        Query.raw<User>('User.create({ name: "Dan", age: 50, active: true })'),
        ORIGIN,
      );
      const upd = await client.prepare(Query.raw<User>(`User.get(${dan.id}).update({ age: 51 })`));
      await client.executePreparedWithOrigin(upd, ORIGIN);
      await client.executeWithOrigin(Query.raw<User>(`User.get(${dan.id}).delete()`), ORIGIN);
      const eve = await client.create(Query.raw<User>('User.create({ name: "Eve" })'));

      for (const kind of ["create", "update", "delete"]) {
        const n = (await everyone.next()).value as Notification;
        assert.ok(n.type === "change");
        assert.equal(n.change.kind, kind);
        assert.equal(n.change.id, dan.id);
        assert.equal(n.change.origin, ORIGIN, "origin survives the wire losslessly");
      }
      const plain = (await everyone.next()).value as Notification;
      assert.ok(plain.type === "change");
      assert.equal(plain.change.id, eve.id);
      assert.equal(plain.change.origin, undefined, "an untagged write has no origin");
      const first = (await others.next()).value as Notification;
      assert.ok(first.type === "change");
      assert.equal(first.change.id, eve.id, "the excluding subscriber skipped every tagged event");
    } finally {
      everyone.close();
      others.close();
    }
  }),
);

const TXN_SCHEMA = `type Label {
  name: String @unique
  messages: [Message] @inverse(Message.labels)
}
type Message {
  subject: String
  step: u64
  labels: [Label]
}
type MessageContent {
  body: String
  message: Message @on_delete(cascade)
}
`;

interface Message {
  subject: string | null;
  step: bigint | null;
}

/** A message, its content (pointing at it), a new label linked to it, and a guarded update. */
function messageWrite(tx: Transaction, subject: string, label: string) {
  const m = tx.create("Message", { subject, step: 1 }).placeholder();
  tx.create("MessageContent", { body: "b" }).setRef("message", m);
  const l = tx.create("Label", { name: label }).placeholder();
  tx.link("Message", m, "Label", l);
  tx.update("Message", m, { step: 2 }).onlyIf(".step == 1");
  return m;
}

test("write transactions against a real server", { skip: SKIP }, () =>
  withServer(TXN_SCHEMA, async (client) => {
    const count = async (ty: string) => (await client.fetch(Query.all(ty))).length;
    const ORIGIN = 9_007_199_254_740_993n; // 2^53 + 1
    const sub = await client.subscribe(SubscriptionFilter.forType("Message"));
    try {
      // --- placeholders resolve across create, setRef, link and a guarded update ---
      const tx = new Transaction();
      const m = messageWrite(tx, "hi", "inbox");
      const done = await client.transaction(tx, { origin: ORIGIN });
      const id = done.createdId(m);
      assert.equal(typeof id, "bigint");
      assert.equal(done.created(m)?.fields.subject, "hi");
      assert.deepEqual(
        done.results.map((r) => r.kind),
        ["created", "created", "created", "linked", "updated"],
      );
      const upd = done.results[4]!;
      assert.ok(upd.kind === "updated");
      assert.equal(upd.id, id);
      assert.equal(upd.object?.fields.step, 2n);
      assert.ok(done.version <= (await client.headVersion()));
      const labels = await client.fetch(Query.raw<{ name: string }>(`Message.get(${id}).labels`));
      assert.deepEqual(labels.map((l) => l.data.name), ["inbox"]);
      const content = await client.fetch(Query.raw<{ body: string }>("MessageContent"));
      assert.equal(content.length, 1);

      // One coalesced event for the message (create + update), at the commit
      // version, carrying the origin.
      const ev = (await sub.next()).value as Notification;
      assert.ok(ev.type === "change");
      assert.equal(ev.change.kind, "create");
      assert.equal(ev.change.id, id);
      assert.equal(ev.change.version, done.version);
      assert.equal(ev.change.origin, ORIGIN);

      // --- a unique violation in the last op: nothing of the transaction lands ---
      const before = [await count("Message"), await count("MessageContent"), await count("Label")];
      const bad = new Transaction();
      messageWrite(bad, "again", "other");
      bad.create("Label", { name: "inbox" });
      await assert.rejects(
        client.transaction(bad),
        (e) => e instanceof RhypedbError && e.code === "server" && /name/.test(e.message),
      );
      const after = [await count("Message"), await count("MessageContent"), await count("Label")];
      assert.deepEqual(after, before, "a failed transaction applies nothing");

      // --- a guard that does not hold aborts everything too ---
      const guarded = new Transaction();
      guarded.create("Label", { name: "guarded" });
      guarded.delete("Message", id!).onlyIf(".step == 1");
      await assert.rejects(client.transaction(guarded), (e) => e instanceof RhypedbError && e.code === "server");
      assert.equal(await count("Label"), before[2]);
      await client.ping();

      // --- a text transaction block through the query path ---
      const text = `transaction { Message.get(${id}).update({ step: 6 }); let $l = Label.create({ name: "x" }); }`;
      const result = await client.query(text);
      assert.ok(result.kind === "transaction");
      assert.equal(result.result.results.length, 2);
      const r0 = result.result.results[0]!;
      assert.ok(r0.kind === "updated" && r0.id === id);
      assert.equal(result.result.results[1]!.kind, "created");
      const rows = await client.fetch(Query.raw<Message>(`transaction { Message.get(${id}).update({ step: 7 }) }`));
      assert.deepEqual(rows.map((r) => [r.id, r.data.step]), [[id, 7n]]);
      // The second update event (the block's) follows, untagged.
      const ev2 = (await sub.next()).value as Notification;
      assert.ok(ev2.type === "change");
      assert.equal(ev2.change.kind, "update");
      assert.equal(ev2.change.version, result.result.version);
      assert.equal(ev2.change.origin, undefined);
    } finally {
      sub.close();
    }
  }),
);
