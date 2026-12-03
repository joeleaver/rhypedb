//! HTTP connections that let a client read an early rejection (GH #108).
//!
//! A handler can answer before it has read the whole request body: the body
//! limit's 413, or any 4xx decided from the headers alone. hyper then stops
//! reading and closes the connection once the response is written. Closing a
//! TCP socket that still has unread input makes the kernel send RST rather
//! than FIN, and the RST throws away whatever the client had not read yet. A
//! client still writing its body gets EPIPE or ECONNRESET instead of the
//! status, and most clients (ureq, curl, browsers) write the whole body before
//! they read the response.
//!
//! The fix is the lingering close that nginx and Apache do:
//! 1. [`close_if_body_unread`] marks every HTTP/1 response that was produced
//!    before the request body was read to its end with `Connection: close`, so
//!    the client knows the connection ends after it, and flags the connection.
//! 2. When hyper shuts a flagged connection down, [`LingeringStream`]
//!    half-closes the write side, so the FIN follows the response, then reads
//!    and discards what the client still sends. It stops when the client
//!    closes its side, after [`LINGER_MAX_BYTES`], or after
//!    [`LINGER_TIMEOUT`], whichever comes first, and only then is the socket
//!    closed. The bounds keep a lingering connection from being a way to hold
//!    a socket open, or to make the server read without limit.
//!
//! Connections without the flag shut down at once, as before: an idle
//! keep-alive connection closed by a graceful shutdown never lingers. A
//! connection that is lingering when a graceful shutdown starts delays it by at
//! most [`LINGER_TIMEOUT`]. A connection hyper ends with an error (an IO or
//! parse failure) is dropped without a shutdown, so it does not linger; there
//! is no response to save then.
//!
//! [`serve_http`] wires both in; every HTTP listener the server runs must be
//! served through it.

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, ready};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes, HttpBody};
use axum::extract::connect_info::{Connected, IntoMakeServiceWithConnectInfo};
use axum::extract::{ConnectInfo, Request};
use axum::http::{HeaderValue, Version, header};
use axum::middleware::{AddExtension, Next};
use axum::response::Response;
use axum::serve::{IncomingStream, Listener, Serve};
use http_body::{Frame, SizeHint};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::Sleep;

#[cfg(test)]
mod tests;

/// The longest a connection lingers after its response, waiting for the
/// client to finish sending. Long enough for a client on a slow link to finish
/// a body a few MiB over the limit; short enough that lingering connections
/// can't pile up.
pub(crate) const LINGER_TIMEOUT: Duration = Duration::from_secs(5);

/// The most a lingering connection reads and discards. Four times axum's
/// default 2 MiB body limit: a client that overshoots the limit by less than
/// that reads its 413; one that sends more is cut off (it gets a reset, as
/// every client did before the lingering close).
pub(crate) const LINGER_MAX_BYTES: usize = 8 << 20;

/// The size of each discarding read while lingering.
const DRAIN_CHUNK: usize = 16 << 10;

/// The future [`serve_http`] returns: await it, or call
/// `with_graceful_shutdown` on it, as on `axum::serve`'s.
pub(crate) type HttpServe = Serve<
    LingeringListener,
    IntoMakeServiceWithConnectInfo<Router, LingerOnClose>,
    AddExtension<Router, ConnectInfo<LingerOnClose>>,
>;

/// Serve `app` on `listener` the way `axum::serve` does, plus the lingering
/// close for responses sent before the request body was read.
///
/// Add every layer to `app` before passing it in: a response produced by a
/// layer wrapped around the result would bypass [`close_if_body_unread`].
pub(crate) fn serve_http(listener: TcpListener, app: Router) -> HttpServe {
    serve_lingering(LingeringListener::new(listener), app)
}

/// [`serve_http`] on a listener with its own [`LingerBounds`].
fn serve_lingering(listener: LingeringListener, app: Router) -> HttpServe {
    // `layer` after every route and the fallback, so it wraps all of them.
    let app = app.layer(axum::middleware::from_fn(close_if_body_unread));
    axum::serve(listener, app.into_make_service_with_connect_info::<LingerOnClose>())
}

/// How long and how much a [`LingeringStream`] drains before it closes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LingerBounds {
    pub(crate) timeout: Duration,
    pub(crate) max_bytes: usize,
}

impl Default for LingerBounds {
    fn default() -> Self {
        Self { timeout: LINGER_TIMEOUT, max_bytes: LINGER_MAX_BYTES }
    }
}

/// A [`TcpListener`] whose connections are [`LingeringStream`]s.
pub(crate) struct LingeringListener {
    inner: TcpListener,
    bounds: LingerBounds,
}

impl LingeringListener {
    pub(crate) fn new(inner: TcpListener) -> Self {
        Self::with_bounds(inner, LingerBounds::default())
    }

    pub(crate) fn with_bounds(inner: TcpListener, bounds: LingerBounds) -> Self {
        Self { inner, bounds }
    }
}

impl Listener for LingeringListener {
    type Io = LingeringStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        // axum's own accept: it retries, and backs off on errors such as EMFILE.
        let (stream, addr) = Listener::accept(&mut self.inner).await;
        (LingeringStream::new(stream, self.bounds), addr)
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Listener::local_addr(&self.inner)
    }
}

/// A connection's flag, shared between its [`LingeringStream`] and the
/// requests on it: set when a response went out before its request body was
/// read to the end. It reaches the requests as `ConnectInfo<LingerOnClose>`.
#[derive(Clone, Debug)]
pub(crate) struct LingerOnClose(Arc<AtomicBool>);

impl LingerOnClose {
    fn request(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn requested(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Connected<IncomingStream<'_, LingeringListener>> for LingerOnClose {
    fn connect_info(stream: IncomingStream<'_, LingeringListener>) -> Self {
        stream.io().linger.clone()
    }
}

/// Middleware: if the response is ready while the request body is not read to
/// its end, close the connection after the response, lingering (see the module
/// docs). Requests without a body, and HTTP/2 (which ends a stream with
/// RST_STREAM rather than closing the connection), pass through untouched.
///
/// "Read to its end" is judged when the handler returns its response. No
/// handler here hands the request body to its response body to read later; one
/// that did would have its connection closed after the response, which is
/// still correct.
pub(crate) async fn close_if_body_unread(req: Request, next: Next) -> Response {
    let linger = req.extensions().get::<ConnectInfo<LingerOnClose>>().map(|info| info.0.clone());
    let Some(linger) = linger else {
        return next.run(req).await;
    };
    let http1 = matches!(req.version(), Version::HTTP_09 | Version::HTTP_10 | Version::HTTP_11);
    if !http1 || req.body().is_end_stream() {
        return next.run(req).await;
    }

    let read_to_end = Arc::new(AtomicBool::new(false));
    let req = req.map(|inner| {
        Body::new(TrackEnd { inner, read_to_end: Arc::clone(&read_to_end) })
    });
    let mut response = next.run(req).await;
    if !read_to_end.load(Ordering::Acquire) {
        response.headers_mut().insert(header::CONNECTION, HeaderValue::from_static("close"));
        linger.request();
    }
    response
}

/// A request body that records whether it was read to its end.
struct TrackEnd {
    inner: Body,
    read_to_end: Arc<AtomicBool>,
}

impl HttpBody for TrackEnd {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        // A reader may stop at the last frame once `is_end_stream` says so,
        // without polling for the `None` after it: count either as the end.
        if matches!(polled, Poll::Ready(None)) || self.inner.is_end_stream() {
            self.read_to_end.store(true, Ordering::Release);
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// A [`TcpStream`] whose shutdown lingers when its [`LingerOnClose`] flag is
/// set. Reads and writes pass straight through.
pub(crate) struct LingeringStream {
    inner: TcpStream,
    linger: LingerOnClose,
    bounds: LingerBounds,
    close: Close,
}

/// Where a [`LingeringStream`]'s shutdown is.
enum Close {
    /// Not shut down yet.
    Open,
    /// The write side is shut; reading and discarding what the client sends.
    Draining { deadline: Pin<Box<Sleep>>, drained: usize },
    /// Done: the socket can be closed without a reset.
    Done,
}

impl LingeringStream {
    pub(crate) fn new(inner: TcpStream, bounds: LingerBounds) -> Self {
        let linger = LingerOnClose(Arc::new(AtomicBool::new(false)));
        Self { inner, linger, bounds, close: Close::Open }
    }

    #[cfg(test)]
    pub(crate) fn linger_handle(&self) -> LingerOnClose {
        self.linger.clone()
    }

    /// Read and discard until the client closes, a read fails, the deadline
    /// passes, or `max_bytes` have been read.
    fn poll_drain(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        let Close::Draining { deadline, drained } = &mut self.close else {
            return Poll::Ready(());
        };
        let mut scratch = [0u8; DRAIN_CHUNK];
        loop {
            if deadline.as_mut().poll(cx).is_ready() {
                return Poll::Ready(());
            }
            let mut buf = ReadBuf::new(&mut scratch);
            match ready!(Pin::new(&mut self.inner).poll_read(cx, &mut buf)) {
                // A reset or other error: there is nothing left to save.
                Err(_) => return Poll::Ready(()),
                Ok(()) if buf.filled().is_empty() => return Poll::Ready(()),
                Ok(()) => {
                    *drained += buf.filled().len();
                    if *drained >= self.bounds.max_bytes {
                        return Poll::Ready(());
                    }
                }
            }
        }
    }
}

impl AsyncRead for LingeringStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for LingeringStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = &mut *self;
        if let Close::Open = this.close {
            // The FIN goes out after everything already written: the response.
            ready!(Pin::new(&mut this.inner).poll_shutdown(cx))?;
            this.close = if this.linger.requested() {
                let deadline = Box::pin(tokio::time::sleep(this.bounds.timeout));
                Close::Draining { deadline, drained: 0 }
            } else {
                Close::Done
            };
        }
        ready!(this.poll_drain(cx));
        this.close = Close::Done;
        Poll::Ready(Ok(()))
    }
}
