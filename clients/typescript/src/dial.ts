//! Shared TCP dialer: connect a `net.Socket` with TCP_NODELAY, TCP keepalive and
//! an optional connect deadline. Used by both the request/response client and
//! the dedicated subscription connection.

import { connect as tcpConnect, type Socket } from "node:net";

import { RhypedbError } from "./errors.ts";

/** How [`dialSocket`] sets up a connection. */
export interface DialOptions {
  /** Bound on the TCP connect, in milliseconds. `undefined` = no bound. */
  connectTimeoutMs: number | undefined;
  /**
   * Turn on TCP keepalive, probing after this much idle time in milliseconds
   * (`socket.setKeepAlive(true, delay)`; `0` keeps the OS's idle time). `null`
   * leaves keepalive off.
   */
  keepAliveInitialDelayMs: number | null;
}

export function dialSocket(host: string, port: number, opts: DialOptions): Promise<Socket> {
  const { connectTimeoutMs, keepAliveInitialDelayMs } = opts;
  return new Promise<Socket>((resolve, reject) => {
    const socket = tcpConnect({ host, port });
    socket.setNoDelay(true);
    if (keepAliveInitialDelayMs !== null) socket.setKeepAlive(true, keepAliveInitialDelayMs);
    let settled = false;
    const timer =
      connectTimeoutMs !== undefined
        ? setTimeout(() => {
            if (settled) return;
            settled = true;
            socket.destroy();
            reject(new RhypedbError("connect", "connect timed out"));
          }, connectTimeoutMs)
        : null;
    const onError = (e: Error) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      reject(new RhypedbError("connect", e.message));
    };
    socket.once("error", onError);
    socket.once("connect", () => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      socket.removeListener("error", onError);
      resolve(socket);
    });
  });
}
