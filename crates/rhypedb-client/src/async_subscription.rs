//! The async change-event subscription ([`AsyncSubscription`]), behind the
//! `async` cargo feature: the async parallel to the sync
//! [`Subscription`](crate::Subscription), with the same handshake, heartbeat
//! and notification semantics.

use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use rhypedb_subscribe::SubscriptionFilter;
use rhypedb_wire::protocol::{self, FrameReader};
use tokio::net::TcpStream;
use tokio::time::{Instant, Sleep};
use tokio_stream::Stream;

use crate::async_client::{dial, with_timeout};
use crate::subscription::{classify_ack, silence_deadline, Ack, HANDLE};
use crate::{server_error, ChangeNotification, ClientConfig, Error, Notification, Result};

/// A live change-event subscription on a dedicated connection, as an async
/// [`Stream`] of `Result<Notification>`.
///
/// Poll it with `tokio_stream::StreamExt::next` (or any `futures` `StreamExt`), or
/// call [`next_event`](Self::next_event) directly. The first stream error or
/// end-of-stream surfaces once as `Some(Err(..))`, after which the stream yields
/// `None`; a malformed *event payload* surfaces as an error but does NOT end the
/// stream (the framing is intact), mirroring the sync [`Subscription`].
///
/// With a granted heartbeat (see [`heartbeat_interval`](Self::heartbeat_interval)),
/// a connection that stays silent for
/// [`HEARTBEAT_MISSES`](protocol::HEARTBEAT_MISSES) intervals ends the stream
/// with [`Error::HeartbeatTimeout`]: the connection is presumed dead, so
/// resubscribe and reconcile.
///
/// To cancel, stop polling and drop it: dropping the `AsyncSubscription` closes
/// its connection, which the server treats as an implicit unsubscribe. The read
/// is cancel-safe (it goes through the wire crate's [`FrameReader`]), so dropping
/// a `next()` future mid-frame is safe. For an explicit, acknowledged teardown,
/// [`unsubscribe`](Self::unsubscribe).
///
/// [`Subscription`]: crate::Subscription
#[derive(Debug)]
pub struct AsyncSubscription {
    stream: TcpStream,
    /// Cancel-safe inbound reader; retains partially-read bytes across a dropped
    /// poll, so racing this stream in a `select!` never desyncs the framing.
    reader: FrameReader,
    /// The subscription handle (the `SUBSCRIBE` frame's `req_id`); the server tags
    /// every pushed frame with it and it is the `UNSUBSCRIBE` target.
    handle: u32,
    /// Reused for the `UNSUBSCRIBE` write.
    write_timeout: Option<Duration>,
    /// The granted heartbeat interval, or `None` when the server does not
    /// heartbeat (none asked for, or a server that predates heartbeats).
    heartbeat: Option<Duration>,
    /// Fires when the connection has been silent for the heartbeat deadline;
    /// pushed back whenever bytes arrive. `None` without a heartbeat.
    silence: Option<Pin<Box<Sleep>>>,
    /// The filter's `exclude_origin`, applied CLIENT-SIDE (the wire subscribe
    /// filter can't carry it): `Change` events whose `origin` matches are dropped
    /// by both [`next_event`](Self::next_event) and the [`Stream`] impl, so
    /// [`SubscriptionFilter::excluding_origin`] works over the network too.
    exclude_origin: Option<u64>,
    /// Latches once the stream ends (EOF, a terminal frame or a heartbeat
    /// timeout) so it stops after surfacing the cause exactly once.
    ended: bool,
}

impl AsyncSubscription {
    /// Dial a fresh connection, run the `SUBSCRIBE → RESP_SUBSCRIBED` handshake
    /// (the ack precedes any event, as in the sync path), and return the live
    /// subscription. (Crate-internal; reached via
    /// [`AsyncClient::subscribe`](crate::AsyncClient::subscribe).)
    ///
    /// `config`'s `read_timeout` bounds each handshake read; `write_timeout`
    /// each send. Against a server that predates heartbeats, the subscribe is
    /// resent without asking for them (the rejected one registered nothing).
    pub(crate) async fn open(
        addr: SocketAddr,
        config: &ClientConfig,
        filter: &SubscriptionFilter,
    ) -> Result<Self> {
        let mut stream = dial(addr, config).await?;
        // Read the ack through the FrameReader from the start, so any bytes read
        // ahead of the ack stay buffered for the event stream.
        let mut reader = FrameReader::new();
        let mut request = config.heartbeat_request_ms();
        let heartbeat = loop {
            let payload = protocol::encode_subscribe_request(filter, request);
            let mut buf = Vec::with_capacity(9 + payload.len());
            with_timeout(
                config.write_timeout,
                protocol::write_frame_buffered(&mut stream, &mut buf, HANDLE, protocol::REQ_SUBSCRIBE, |b| {
                    b.extend_from_slice(&payload)
                }),
            )
            .await
            .map_err(Error::Io)?;
            let frame = with_timeout(config.read_timeout, reader.next_frame(&mut stream))
                .await
                .map_err(Error::Io)?;
            match classify_ack(&frame, request.is_some())? {
                Ack::Subscribed(granted) => break granted,
                // Only reachable while still asking, so this loops at most twice.
                Ack::RetryWithoutHeartbeat => request = None,
            }
        };
        let silence = heartbeat.map(|hb| Box::pin(tokio::time::sleep(silence_deadline(hb))));
        Ok(AsyncSubscription {
            stream,
            reader,
            handle: HANDLE,
            write_timeout: config.write_timeout,
            heartbeat,
            silence,
            exclude_origin: filter.exclude_origin,
            ended: false,
        })
    }

    /// The heartbeat interval the server granted, or `None` when it does not
    /// heartbeat this subscription (none was asked for, or the server predates
    /// heartbeats, in which case a half-open connection is not detected unless
    /// [`ClientConfig::keepalive`] catches it).
    pub fn heartbeat_interval(&self) -> Option<Duration> {
        self.heartbeat
    }

    /// Await the next [`Notification`]. Cancel-safe (it only polls the
    /// cancel-safe [`FrameReader`] and the silence timer). Returns
    /// [`Error::Io`] on EOF / socket error and [`Error::HeartbeatTimeout`] when
    /// the connection goes silent past the heartbeat deadline (both latch the
    /// subscription ended); a malformed event payload errors but leaves the
    /// subscription live. After it has ended, returns [`Error::Closed`].
    /// Heartbeat frames are consumed here and never surface as notifications.
    pub async fn next_event(&mut self) -> Result<Notification> {
        if self.ended {
            return Err(Error::Closed);
        }
        std::future::poll_fn(|cx| self.poll_event(cx)).await
    }

    /// The shared read loop behind [`next_event`](Self::next_event) and the
    /// [`Stream`] impl: the next notification, skipping heartbeats and
    /// own-origin events, or the error that ended (or did not end) the stream.
    fn poll_event(&mut self, cx: &mut Context<'_>) -> Poll<Result<Notification>> {
        loop {
            let before = self.reader.bytes_received();
            let polled = self.reader.poll_next_frame(cx, &mut self.stream);
            // Any bytes prove the peer alive, whole frame or not.
            if self.reader.bytes_received() != before
                && let (Some(silence), Some(hb)) = (self.silence.as_mut(), self.heartbeat)
            {
                silence.as_mut().reset(Instant::now() + silence_deadline(hb));
            }
            match polled {
                Poll::Ready(Ok(frame)) => match self.classify(frame) {
                    Ok(Some(n)) if !self.is_excluded(&n) => return Poll::Ready(Ok(n)),
                    // A heartbeat, or our OWN-origin event (client-side
                    // exclude_origin): read the next frame.
                    Ok(_) => continue,
                    Err(e) => return Poll::Ready(Err(e)),
                },
                Poll::Ready(Err(e)) => {
                    self.ended = true;
                    return Poll::Ready(Err(Error::Io(e)));
                }
                Poll::Pending => {
                    // Poll the timer only now, so its waker is registered for
                    // the (possibly just reset) deadline whenever we park.
                    if let (Some(silence), Some(hb)) = (self.silence.as_mut(), self.heartbeat)
                        && silence.as_mut().poll(cx).is_ready()
                    {
                        self.ended = true;
                        return Poll::Ready(Err(Error::HeartbeatTimeout(silence_deadline(hb))));
                    }
                    return Poll::Pending;
                }
            }
        }
    }

    /// Whether a notification is an own-origin `Change` to drop under the filter's
    /// client-side [`exclude_origin`](AsyncSubscription::exclude_origin).
    fn is_excluded(&self, n: &Notification) -> bool {
        match self.exclude_origin {
            Some(ex) => matches!(n, Notification::Change(c) if c.origin == Some(ex)),
            None => false,
        }
    }

    /// Map a pushed frame to a [`Notification`], `None` for a heartbeat, or an
    /// error. Sets `ended` for a terminal frame; a malformed *event payload*
    /// (framing intact) errors but leaves the subscription live.
    fn classify(&mut self, frame: protocol::Frame) -> Result<Option<Notification>> {
        match frame.kind {
            protocol::RESP_HEARTBEAT => Ok(None),
            protocol::RESP_EVENT => {
                let wire = protocol::decode_event_payload(&frame.payload).map_err(Error::Io)?;
                Ok(Some(Notification::Change(ChangeNotification::from_wire(wire)?)))
            }
            protocol::RESP_SUBLAGGED => Ok(Some(Notification::Lagged)),
            // Neither is part of the post-subscribe push protocol; treat as terminal.
            protocol::RESP_ERROR => {
                self.ended = true;
                Err(server_error(&frame.payload))
            }
            other => {
                self.ended = true;
                Err(Error::UnexpectedResponse(other))
            }
        }
    }

    /// Cleanly close the subscription: send `UNSUBSCRIBE`, drain any events the
    /// server had already pushed ahead of the ack, and await the `DONE`
    /// acknowledgement. (Dropping the subscription instead just closes the
    /// connection, which the server also treats as an unsubscribe — without the
    /// explicit ack.) With a heartbeat, the drain gives up with
    /// [`Error::HeartbeatTimeout`] if the server goes silent past the deadline.
    pub async fn unsubscribe(mut self) -> Result<()> {
        let payload = protocol::encode_unsubscribe_payload(self.handle);
        let mut buf = Vec::with_capacity(9 + payload.len());
        with_timeout(
            self.write_timeout,
            protocol::write_frame_buffered(
                &mut self.stream,
                &mut buf,
                self.handle,
                protocol::REQ_UNSUBSCRIBE,
                |b| b.extend_from_slice(&payload),
            ),
        )
        .await
        .map_err(Error::Io)?;
        // Events queued before the server processed the UNSUBSCRIBE arrive ahead
        // of the DONE ack — discard them until the ack (or an error).
        let deadline = self.heartbeat.map(silence_deadline);
        loop {
            let next = self.reader.next_frame(&mut self.stream);
            let read = match deadline {
                Some(d) => tokio::time::timeout(d, next)
                    .await
                    .map_err(|_elapsed| Error::HeartbeatTimeout(d))?,
                None => next.await,
            };
            let frame = read.map_err(Error::Io)?;
            match frame.kind {
                protocol::RESP_DONE => return Ok(()),
                protocol::RESP_EVENT | protocol::RESP_SUBLAGGED | protocol::RESP_HEARTBEAT => continue,
                protocol::RESP_ERROR => return Err(server_error(&frame.payload)),
                other => return Err(Error::UnexpectedResponse(other)),
            }
        }
    }
}

impl Stream for AsyncSubscription {
    type Item = Result<Notification>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // `AsyncSubscription` is `Unpin` (TcpStream, FrameReader and the boxed
        // timer are), so we can take a plain `&mut`.
        let this = self.get_mut();
        if this.ended {
            return Poll::Ready(None);
        }
        this.poll_event(cx).map(Some)
    }
}
