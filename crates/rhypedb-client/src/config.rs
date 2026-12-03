//! Connection options ([`ClientConfig`], [`TcpKeepalive`]) and the socket setup
//! every client connection shares: the blocking dialer, `TCP_NODELAY`, and TCP
//! keepalive.

use std::io;
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::{Error, Result};

/// The subscription heartbeat interval a [`ClientConfig`] asks for by default.
/// With [`HEARTBEAT_MISSES`](rhypedb_wire::protocol::HEARTBEAT_MISSES) = 3, a
/// dead subscription connection is reported after about 90 s of silence.
pub const DEFAULT_SUBSCRIPTION_HEARTBEAT: Duration = Duration::from_secs(30);

/// Connection options.
///
/// Defaults: `TCP_NODELAY` on, no connect/read/write timeouts, no TCP
/// keepalive, and subscriptions ask for a heartbeat every
/// [`DEFAULT_SUBSCRIPTION_HEARTBEAT`]. Build one with struct-update syntax:
///
/// ```
/// use std::time::Duration;
/// use rhypedb_client::{ClientConfig, TcpKeepalive};
/// let config = ClientConfig {
///     read_timeout: Some(Duration::from_secs(10)),
///     keepalive: Some(TcpKeepalive::new(Duration::from_secs(60))),
///     ..ClientConfig::default()
/// };
/// ```
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// Bound on the initial TCP connect. `None` = OS default.
    pub connect_timeout: Option<Duration>,
    /// Per-read socket timeout. `None` = block indefinitely. A subscription
    /// applies it only to its `SUBSCRIBE` handshake: its event reads wait for
    /// sparse pushes and are bounded by the heartbeat deadline instead.
    pub read_timeout: Option<Duration>,
    /// Per-write socket timeout. `None` = block indefinitely.
    pub write_timeout: Option<Duration>,
    /// TCP keepalive, applied to every socket this client opens (its query
    /// connection and each subscription connection). `None` leaves the OS
    /// default, which on most systems is off.
    pub keepalive: Option<TcpKeepalive>,
    /// The heartbeat interval subscriptions ask the server for. The server
    /// clamps it to
    /// [`HEARTBEAT_MIN_MS`](rhypedb_wire::protocol::HEARTBEAT_MIN_MS)`..=`[`HEARTBEAT_MAX_MS`](rhypedb_wire::protocol::HEARTBEAT_MAX_MS)
    /// and pushes a heartbeat every granted interval; a subscription that hears
    /// nothing for [`HEARTBEAT_MISSES`](rhypedb_wire::protocol::HEARTBEAT_MISSES)
    /// intervals fails with [`Error::HeartbeatTimeout`]. Against a server that
    /// predates heartbeats the subscription runs without them (see
    /// [`Subscription::heartbeat_interval`](crate::Subscription::heartbeat_interval)).
    /// `None` asks for no heartbeat: a quiet subscription then waits
    /// indefinitely, and a half-open connection goes unnoticed unless
    /// [`keepalive`](Self::keepalive) catches it.
    pub subscription_heartbeat: Option<Duration>,
}

impl Default for ClientConfig {
    fn default() -> Self {
        ClientConfig {
            connect_timeout: None,
            read_timeout: None,
            write_timeout: None,
            keepalive: None,
            subscription_heartbeat: Some(DEFAULT_SUBSCRIPTION_HEARTBEAT),
        }
    }
}

impl ClientConfig {
    /// The requested subscription heartbeat in wire milliseconds (saturating;
    /// the server clamps it anyway).
    pub(crate) fn heartbeat_request_ms(&self) -> Option<u32> {
        self.subscription_heartbeat
            .map(|d| u32::try_from(d.as_millis()).unwrap_or(u32::MAX))
    }
}

/// TCP keepalive settings (`SO_KEEPALIVE` plus `TCP_KEEPIDLE` /
/// `TCP_KEEPINTVL` / `TCP_KEEPCNT` or the platform's equivalents).
///
/// The OS probes an idle connection after [`idle`](Self::idle), then every
/// [`interval`](Self::interval), and drops it after [`retries`](Self::retries)
/// unanswered probes; a blocked read then fails. `None` for `interval` or
/// `retries` keeps the OS default for that knob.
///
/// `interval` and `retries` are supported on Linux, Android, the BSDs, macOS
/// and the other Apple platforms, illumos, Fuchsia, Cygwin and Windows (on
/// Windows the probe count is fixed by the OS on versions before Windows 10
/// 1703). Elsewhere, setting them makes the connect fail with an
/// [`Unsupported`](io::ErrorKind::Unsupported) error rather than be ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpKeepalive {
    /// Idle time before the first probe.
    pub idle: Duration,
    /// Time between probes. `None` = OS default.
    pub interval: Option<Duration>,
    /// Unanswered probes before the connection is dropped. `None` = OS default.
    pub retries: Option<u32>,
}

impl TcpKeepalive {
    /// Keepalive with the given idle time and the OS defaults for the rest.
    pub fn new(idle: Duration) -> Self {
        TcpKeepalive {
            idle,
            interval: None,
            retries: None,
        }
    }

    /// Set the time between probes.
    pub fn with_interval(mut self, interval: Duration) -> Self {
        self.interval = Some(interval);
        self
    }

    /// Set the number of unanswered probes before the connection is dropped.
    pub fn with_retries(mut self, retries: u32) -> Self {
        self.retries = Some(retries);
        self
    }

    /// Translate to `socket2`'s builder, refusing knobs this platform lacks.
    fn to_socket2(self) -> io::Result<socket2::TcpKeepalive> {
        let ka = socket2::TcpKeepalive::new().with_time(self.idle);
        tune(ka, self.interval, self.retries)
    }
}

#[cfg(any(
    target_os = "android",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "fuchsia",
    target_os = "illumos",
    target_os = "ios",
    target_os = "visionos",
    target_os = "linux",
    target_os = "macos",
    target_os = "netbsd",
    target_os = "tvos",
    target_os = "watchos",
    target_os = "windows",
    target_os = "cygwin",
))]
fn tune(
    mut ka: socket2::TcpKeepalive,
    interval: Option<Duration>,
    retries: Option<u32>,
) -> io::Result<socket2::TcpKeepalive> {
    if let Some(i) = interval {
        ka = ka.with_interval(i);
    }
    if let Some(r) = retries {
        ka = ka.with_retries(r);
    }
    Ok(ka)
}

#[cfg(not(any(
    target_os = "android",
    target_os = "dragonfly",
    target_os = "freebsd",
    target_os = "fuchsia",
    target_os = "illumos",
    target_os = "ios",
    target_os = "visionos",
    target_os = "linux",
    target_os = "macos",
    target_os = "netbsd",
    target_os = "tvos",
    target_os = "watchos",
    target_os = "windows",
    target_os = "cygwin",
)))]
fn tune(
    ka: socket2::TcpKeepalive,
    interval: Option<Duration>,
    retries: Option<u32>,
) -> io::Result<socket2::TcpKeepalive> {
    if interval.is_some() || retries.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "TCP keepalive interval/retries are not supported on this platform",
        ));
    }
    Ok(ka)
}

/// Apply the socket options every client connection shares: `TCP_NODELAY` and
/// the configured keepalive. Works on any socket `socket2` can borrow (std and
/// tokio `TcpStream` alike).
pub(crate) fn configure_socket<'s, S>(socket: &'s S, config: &ClientConfig) -> Result<()>
where
    socket2::SockRef<'s>: From<&'s S>,
{
    let sock = socket2::SockRef::from(socket);
    sock.set_tcp_nodelay(true).map_err(Error::Connect)?;
    if let Some(ka) = config.keepalive {
        let params = ka.to_socket2().map_err(Error::Connect)?;
        sock.set_tcp_keepalive(&params).map_err(Error::Connect)?;
    }
    Ok(())
}

/// Dial a blocking connection, honoring the connect deadline, and apply the
/// shared socket options. With a deadline, each resolved address is tried in
/// turn (mirroring `TcpStream::connect`'s resolution).
pub(crate) fn dial<A: ToSocketAddrs>(addr: A, config: &ClientConfig) -> Result<TcpStream> {
    let stream = match config.connect_timeout {
        Some(timeout) => {
            let addrs = addr.to_socket_addrs().map_err(Error::Connect)?;
            let mut last = None;
            let mut connected = None;
            for sa in addrs {
                match TcpStream::connect_timeout(&sa, timeout) {
                    Ok(s) => {
                        connected = Some(s);
                        break;
                    }
                    Err(e) => last = Some(e),
                }
            }
            connected.ok_or_else(|| {
                Error::Connect(last.unwrap_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "no addresses to connect to")
                }))
            })?
        }
        None => TcpStream::connect(addr).map_err(Error::Connect)?,
    };
    configure_socket(&stream, config)?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_ask_for_a_heartbeat_and_leave_keepalive_off() {
        let c = ClientConfig::default();
        assert_eq!(c.subscription_heartbeat, Some(DEFAULT_SUBSCRIPTION_HEARTBEAT));
        assert_eq!(c.heartbeat_request_ms(), Some(30_000));
        assert_eq!(c.keepalive, None);
    }

    #[test]
    fn heartbeat_request_saturates() {
        let c = ClientConfig {
            subscription_heartbeat: Some(Duration::from_secs(u64::MAX / 2)),
            ..ClientConfig::default()
        };
        assert_eq!(c.heartbeat_request_ms(), Some(u32::MAX));
        let off = ClientConfig {
            subscription_heartbeat: None,
            ..ClientConfig::default()
        };
        assert_eq!(off.heartbeat_request_ms(), None);
    }

    fn keepalive_config() -> ClientConfig {
        ClientConfig {
            keepalive: Some(
                TcpKeepalive::new(Duration::from_secs(61))
                    .with_interval(Duration::from_secs(7))
                    .with_retries(4),
            ),
            ..ClientConfig::default()
        }
    }

    /// Read the keepalive settings back off a socket and check they are the
    /// configured ones.
    fn assert_keepalive_applied<'s, S>(socket: &'s S)
    where
        socket2::SockRef<'s>: From<&'s S>,
    {
        let sock = socket2::SockRef::from(socket);
        assert!(sock.keepalive().unwrap(), "SO_KEEPALIVE must be on");
        assert!(sock.tcp_nodelay().unwrap(), "TCP_NODELAY must be on");
        #[cfg(any(target_os = "linux", target_os = "macos", target_os = "freebsd"))]
        {
            assert_eq!(sock.tcp_keepalive_time().unwrap(), Duration::from_secs(61));
            assert_eq!(sock.tcp_keepalive_interval().unwrap(), Duration::from_secs(7));
            assert_eq!(sock.tcp_keepalive_retries().unwrap(), 4);
        }
    }

    #[test]
    fn dial_applies_keepalive() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = dial(listener.local_addr().unwrap(), &keepalive_config()).unwrap();
        assert_keepalive_applied(&stream);
    }

    #[test]
    fn dial_without_keepalive_leaves_it_off() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = dial(listener.local_addr().unwrap(), &ClientConfig::default()).unwrap();
        assert!(!socket2::SockRef::from(&stream).keepalive().unwrap());
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_dial_applies_keepalive() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stream = crate::async_client::dial(addr, &keepalive_config()).await.unwrap();
        assert_keepalive_applied(&stream);
    }
}
