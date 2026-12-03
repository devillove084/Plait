//! Bounded TCP link sampling for hosted execution nodes.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use plait_core::NodeId;
use plait_core::serving::{HostedLinkSample, HostedProbeEndpoint};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::{RwLock, Semaphore};
use tokio::task::JoinSet;

const MEASURE: &[u8; 8] = b"PLTPRB01";
const SNAPSHOT: &[u8; 8] = b"PLTSNP01";
const TIMEOUT: Duration = Duration::from_secs(3);
const SNAPSHOT_BYTES: usize = 64 << 10;
const PROBE_BYTES: usize = 1 << 20;
const CHUNK: usize = 32 << 10;

static NEXT_SAMPLE: AtomicU64 = AtomicU64::new(1);

pub(crate) type Samples = Arc<RwLock<Vec<RecordedSample>>>;

pub(crate) struct RecordedSample {
    pub(crate) sample: HostedLinkSample,
    sampled_at: Instant,
    revision: u64,
}

#[derive(Deserialize, Serialize)]
struct SnapshotSample {
    #[serde(flatten)]
    sample: HostedLinkSample,
    #[serde(default)]
    timing: Option<SampleTiming>,
}

#[derive(Deserialize, Serialize)]
struct SampleTiming {
    age_ms: u64,
    revision: u64,
}

pub(crate) struct ObservedSample {
    pub(crate) sample: HostedLinkSample,
    pub(crate) observer_sampled_at_ms: u64,
    pub(crate) revision: u64,
}

impl RecordedSample {
    fn snapshot(&self) -> SnapshotSample {
        SnapshotSample {
            sample: self.sample,
            timing: Some(SampleTiming {
                age_ms: duration_ms(self.sampled_at.elapsed()),
                revision: self.revision,
            }),
        }
    }
}

impl SnapshotSample {
    fn observe(self, now: u64, round_trip: Duration) -> Option<ObservedSample> {
        let (observer_sampled_at_ms, revision) = match self.timing {
            Some(timing) => {
                // Use the full snapshot round trip as an upper bound on transit age.
                let sampled_at_ms =
                    now.checked_sub(timing.age_ms.saturating_add(duration_ms(round_trip)))?;
                (sampled_at_ms, timing.revision)
            }
            None => (self.sample.sampled_at_ms, self.sample.sampled_at_ms),
        };
        Some(ObservedSample {
            sample: self.sample,
            observer_sampled_at_ms,
            revision,
        })
    }
}

fn duration_ms(value: Duration) -> u64 {
    u64::try_from(value.as_millis()).unwrap_or(u64::MAX)
}

pub(crate) async fn serve(
    listener: TcpListener,
    session: NodeId,
    samples: Samples,
) -> io::Result<()> {
    let capacity = Arc::new(Semaphore::new(8));
    loop {
        let (stream, _) = listener.accept().await?;
        let Ok(permit) = capacity.clone().try_acquire_owned() else {
            continue;
        };
        let samples = samples.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = tokio::time::timeout(TIMEOUT, handle(stream, session, samples)).await;
        });
    }
}

async fn handle(mut stream: TcpStream, session: NodeId, samples: Samples) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut command = [0; 8];
    stream.read_exact(&mut command).await?;
    match &command {
        MEASURE => {
            stream.write_all(session.as_bytes()).await?;
            let mut buffer = [0; CHUNK];
            for _ in 0..PROBE_BYTES / CHUNK {
                stream.read_exact(&mut buffer).await?;
            }
            stream.write_u8(1).await?;
        }
        SNAPSHOT => {
            let records: Vec<_> = samples
                .read()
                .await
                .iter()
                .map(RecordedSample::snapshot)
                .collect();
            let report = serde_json::to_vec(&records)?;
            if report.len() > SNAPSHOT_BYTES {
                return Err(io::Error::other("hosted link snapshot is too large"));
            }
            stream.write_all(session.as_bytes()).await?;
            stream.write_u32(report.len() as u32).await?;
            stream.write_all(&report).await?;
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown link probe request",
            ));
        }
    }
    Ok(())
}

pub(crate) async fn measure(
    local_ip: IpAddr,
    target: HostedProbeEndpoint,
) -> io::Result<RecordedSample> {
    tokio::time::timeout(TIMEOUT, async {
        let socket = if local_ip.is_ipv4() {
            TcpSocket::new_v4()?
        } else {
            TcpSocket::new_v6()?
        };
        socket.bind(SocketAddr::new(local_ip, 0))?;
        let mut stream = socket.connect(target.address).await?;
        stream.set_nodelay(true)?;
        let start = Instant::now();
        stream.write_all(MEASURE).await?;
        check_session(&mut stream, target.session).await?;
        let rtt_ns = u64::try_from(start.elapsed().as_nanos())
            .map_err(io::Error::other)?
            .max(1);
        let start = Instant::now();
        let payload = [0; CHUNK];
        for _ in 0..PROBE_BYTES / CHUNK {
            stream.write_all(&payload).await?;
        }
        if stream.read_u8().await? != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid link probe acknowledgement",
            ));
        }
        let rate = PROBE_BYTES as u128 * 1_000_000_000 / start.elapsed().as_nanos().max(1);
        Ok(RecordedSample {
            sample: HostedLinkSample {
                target: target.host,
                target_session: target.session,
                sampled_at_ms: now_ms()?,
                bytes_per_second: u64::try_from(rate).unwrap_or(u64::MAX).max(1),
                rtt_ns,
            },
            sampled_at: Instant::now(),
            revision: NEXT_SAMPLE.fetch_add(1, Ordering::Relaxed),
        })
    })
    .await?
}

pub(crate) async fn collect(
    endpoints: Vec<HostedProbeEndpoint>,
    sources: Option<&BTreeSet<NodeId>>,
) -> BTreeMap<(NodeId, NodeId), HostedLinkSample> {
    collect_observed(endpoints, sources)
        .await
        .into_iter()
        .map(|(path, observed)| (path, observed.sample))
        .collect()
}

pub(crate) async fn collect_observed(
    endpoints: Vec<HostedProbeEndpoint>,
    sources: Option<&BTreeSet<NodeId>>,
) -> BTreeMap<(NodeId, NodeId), ObservedSample> {
    let sessions: BTreeMap<_, _> = endpoints
        .iter()
        .map(|entry| (entry.host, entry.session))
        .collect();
    let mut requests = JoinSet::new();
    for endpoint in endpoints {
        if sources.is_some_and(|hosts| !hosts.contains(&endpoint.host)) {
            continue;
        }
        requests.spawn(async move {
            let report = tokio::time::timeout(TIMEOUT, snapshot(endpoint)).await??;
            Ok::<_, io::Error>((endpoint.host, report))
        });
    }
    let mut links = BTreeMap::new();
    while let Some(result) = requests.join_next().await {
        if let Ok(Ok((source, samples))) = result {
            for observed in samples {
                let sample = &observed.sample;
                if sample.target != source
                    && sessions.get(&sample.target) == Some(&sample.target_session)
                {
                    links.insert((source, sample.target), observed);
                }
            }
        }
    }
    links
}

async fn snapshot(endpoint: HostedProbeEndpoint) -> io::Result<Vec<ObservedSample>> {
    let started = Instant::now();
    let mut stream = TcpStream::connect(endpoint.address).await?;
    stream.write_all(SNAPSHOT).await?;
    check_session(&mut stream, endpoint.session).await?;
    let len = stream.read_u32().await? as usize;
    if len > SNAPSHOT_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hosted link snapshot is too large",
        ));
    }
    let mut data = vec![0; len];
    stream.read_exact(&mut data).await?;
    let samples: Vec<SnapshotSample> = serde_json::from_slice(&data)?;
    let round_trip = started.elapsed();
    let now = now_ms()?;
    Ok(samples
        .into_iter()
        .filter_map(|sample| sample.observe(now, round_trip))
        .collect())
}

async fn check_session(stream: &mut TcpStream, expected: NodeId) -> io::Result<()> {
    let mut session = [0; NodeId::LEN];
    stream.read_exact(&mut session).await?;
    if &session != expected.as_bytes() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hosted probe session changed",
        ));
    }
    Ok(())
}

pub(crate) fn now_ms() -> io::Result<u64> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?;
    u64::try_from(elapsed.as_millis()).map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_sample() -> HostedLinkSample {
        HostedLinkSample {
            target: NodeId::derive("target"),
            target_session: NodeId::derive("target-session"),
            sampled_at_ms: 1_000,
            bytes_per_second: 2 << 20,
            rtt_ns: 200_000,
        }
    }

    #[test]
    fn probe_age_survives_clock_skew_and_keeps_the_source_revision() {
        let sample = source_sample();
        let encoded = serde_json::to_vec(&SnapshotSample {
            sample,
            timing: Some(SampleTiming {
                age_ms: 100,
                revision: 7,
            }),
        })
        .unwrap();
        let older_reader: HostedLinkSample = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(older_reader, sample);
        let observed = |now| {
            let reading: SnapshotSample = serde_json::from_slice(&encoded).unwrap();
            reading.observe(now, Duration::from_millis(40)).unwrap()
        };
        let first = observed(157_000);
        let second = observed(157_015);
        assert_eq!(first.observer_sampled_at_ms, 156_860);
        assert_eq!(second.observer_sampled_at_ms, 156_875);
        assert_eq!(first.sample, sample);
        assert_eq!(first.revision, 7);
        assert_eq!(first.revision, second.revision);
    }

    #[test]
    fn probe_observations_keep_link_revision_across_clock_steps() {
        let trace = std::env::var_os("PLAIT_TLC_PROBE_CLOCK_TRACE").is_some();
        let readings = [
            ("observer_ahead", 1_000, 157_000, 100, 40, 7, Some(156_860)),
            ("observer_rollback", 1_000, 700, 100, 40, 7, Some(560)),
            ("source_rollback", 30, 900, 20, 30, 8, Some(850)),
            ("age_underflow", 30, 25, 20, 10, 8, None),
        ];
        for (event, source_wall, now, age, rtt, revision, expected) in readings {
            let mut sample = source_sample();
            sample.sampled_at_ms = source_wall;
            let payload = serde_json::to_vec(&SnapshotSample {
                sample,
                timing: Some(SampleTiming {
                    age_ms: age,
                    revision,
                }),
            })
            .unwrap();
            let reading: SnapshotSample = serde_json::from_slice(&payload).unwrap();
            let observed = reading.observe(now, Duration::from_millis(rtt));
            assert_eq!(
                observed
                    .as_ref()
                    .map(|record| record.observer_sampled_at_ms),
                expected,
            );
            let (accepted, observed_at, observed_revision) = match observed {
                Some(record) => {
                    assert_eq!(record.revision, revision);
                    assert_eq!(record.sample, sample);
                    ("TRUE", record.observer_sampled_at_ms, record.revision)
                }
                None => ("FALSE", 0, 0),
            };
            if trace {
                println!(
                    "PLAIT_TLC_PROBE_CLOCK_TRACE [event |-> \"{event}\", sourceWall |-> {source_wall}, now |-> {now}, age |-> {age}, rtt |-> {rtt}, sourceRevision |-> {revision}, accepted |-> {accepted}, observedAt |-> {observed_at}, revision |-> {observed_revision}]",
                );
            }
        }
    }

    #[test]
    fn legacy_snapshot_retains_the_source_timestamp() {
        let sample = source_sample();
        let encoded = serde_json::to_vec(&sample).unwrap();
        let reading: SnapshotSample = serde_json::from_slice(&encoded).unwrap();
        let observed = reading.observe(157_000, Duration::from_millis(40)).unwrap();
        assert_eq!(observed.sample, sample);
        assert_eq!(observed.observer_sampled_at_ms, sample.sampled_at_ms);
        assert_eq!(observed.revision, sample.sampled_at_ms);
    }
}
