use super::*;

const REPLICATED_BYTES_PER_RANK: usize = 64 * 1024;
const TWO_RANK_REPLICATED_LIMIT: usize = 1024 * 1024;
use crate::backend::BackendError;
use crate::compatibility::{ncclRedOpCreatePreMulSum, ncclRedOpDestroy};
use crate::native::{
    PLAIT_PEER_BUSY, PLAIT_PEER_INVALID_ARGUMENT, PlaitPeerCollective, PlaitPeerRequest,
    plaitPeerCollectiveSubmit, plaitPeerRequestDestroy, plaitPeerRequestEnqueue,
    plaitPeerRequestTest, plaitPeerRequestWait,
};
use crate::{
    Comm, DeviceRuntime, NCCL_INVALID_USAGE, NCCL_REMOTE_ERROR, NCCL_SUCCESS, RanklessComm,
    Transport, ncclAllGather, ncclAllReduce, ncclAlltoAll, ncclBroadcast, ncclCommGetAsyncError,
    ncclGroupEnd, ncclGroupStart, ncclRecv, ncclReduce, ncclReduceScatter, ncclSend,
};
use std::ffi::c_void;
use std::sync::atomic::AtomicUsize;

use plait_core::{NodeId, group::GroupId};

fn listeners(world: usize) -> (Vec<Listener>, Vec<Endpoint>) {
    let listeners: Vec<_> = (0..world)
        .map(|index| Listener::bind("127.0.0.1:0".parse().unwrap(), [index as u8; 16]).unwrap())
        .collect();
    let members = listeners.iter().map(Listener::endpoint).collect();
    (listeners, members)
}

fn groups(world: usize) -> Vec<Arc<PeerGroup>> {
    groups_with_timeout(world, Duration::from_secs(8))
}

#[test]
fn direct_metadata_and_tensors_share_the_same_fifo() {
    let peers = groups(2);
    let trace = std::env::var_os("PLAIT_TLC_P2P_METADATA_TRACE").is_some();
    let oversize_rejected = peers[0]
        .send_metadata(1, vec![0; DIRECT_METADATA_LIMIT + 1])
        .is_err();
    assert!(oversize_rejected);
    let metadata = vec![7; DIRECT_METADATA_LIMIT];
    peers[0].send_metadata(1, metadata.clone()).unwrap();
    let tensor = vec![1, 2];
    peers[0].send(1, DataType::Uint8, tensor.clone()).unwrap();
    peers[0].send_metadata(1, Vec::new()).unwrap();
    if trace {
        println!(
            "PLAIT_TLC_P2P_METADATA_TRACE [event |-> \"queued\", metadataBytes |-> {}, tensorBytes |-> {}, oversizeRejected |-> {}]",
            metadata.len(),
            tensor.len(),
            if oversize_rejected { "TRUE" } else { "FALSE" },
        );
    }
    let received_metadata = peers[1].recv_metadata(0).unwrap();
    assert_eq!(received_metadata, metadata);
    if trace {
        println!(
            "PLAIT_TLC_P2P_METADATA_TRACE [event |-> \"metadata\", bytes |-> {}, firstByte |-> {}]",
            received_metadata.len(),
            received_metadata[0],
        );
    }
    let received_tensor = peers[1].recv(0, DataType::Uint8, tensor.len()).unwrap();
    assert_eq!(received_tensor, tensor);
    if trace {
        println!(
            "PLAIT_TLC_P2P_METADATA_TRACE [event |-> \"tensor\", bytes |-> {}, firstByte |-> {}]",
            received_tensor.len(),
            received_tensor[0],
        );
    }
    let fallback = peers[1].recv_metadata(0).unwrap();
    assert!(fallback.is_empty());
    let mut wire = &peers[0].link(1).direct;
    wire.write_all(&direct_header(DIRECT_METADATA_TAG, 1))
        .unwrap();
    wire.write_all(&[8]).unwrap();
    peers[1].cancel();
    let revoked_read_rejected = peers[1].recv_metadata(0).is_err();
    assert!(revoked_read_rejected);
    if trace {
        println!(
            "PLAIT_TLC_P2P_METADATA_TRACE [event |-> \"revoked\", fallbackBytes |-> {}, readRejected |-> {}]",
            fallback.len(),
            if revoked_read_rejected {
                "TRUE"
            } else {
                "FALSE"
            },
        );
    }
}

#[test]
fn direct_metadata_rejects_an_oversized_frame_before_reading_its_body() {
    let peers = groups(2);
    (&peers[0].link(1).direct)
        .write_all(&direct_header(
            DIRECT_METADATA_TAG,
            DIRECT_METADATA_LIMIT + 1,
        ))
        .unwrap();
    assert!(
        peers[1]
            .recv_metadata(0)
            .unwrap_err()
            .to_string()
            .contains("invalid point-to-point length")
    );
    assert!(peers[1].live().is_err());
}

#[test]
fn direct_tensor_receive_rejects_a_metadata_frame_of_the_same_size() {
    let peers = groups(2);
    peers[0].send_metadata(1, vec![9, 8]).unwrap();
    assert!(peers[1].recv(0, DataType::Uint8, 2).is_err());
    assert!(peers[1].live().is_err());
}

#[test]
fn peer_metadata_must_agree_during_bootstrap() {
    let (mut listeners, members) = listeners(2);
    listeners[0].peer_metadata = true;
    listeners[1].peer_metadata = false;
    let timeout = Duration::from_millis(300);
    thread::scope(|scope| {
        for (rank, listener) in listeners.into_iter().enumerate() {
            let members = members.clone();
            scope.spawn(move || assert!(listener.connect(rank, members, timeout).is_err()));
        }
    });
}

#[test]
fn mismatched_group_epochs_cannot_connect_with_the_same_endpoint_manifest() {
    let group = GroupId(NodeId::derive("peer epoch"));
    let old = GroupVersion { group, epoch: 1 };
    let new = GroupVersion { group, epoch: 2 };
    let address = "127.0.0.1:0".parse().unwrap();
    let left = Listener::bind_in_epoch(address, [9; 16], old).unwrap();
    let right = Listener::bind_in_epoch(address, [10; 16], new).unwrap();
    let members = vec![left.endpoint(), right.endpoint()];
    let other_members = members.clone();
    let timeout = Duration::from_secs(2);
    thread::scope(|scope| {
        let peer = scope.spawn(move || left.connect(0, members, timeout).is_err());
        assert!(right.connect(1, other_members, timeout).is_err());
        assert!(peer.join().unwrap());
    });
}

#[test]
fn allreduce_bounds_the_replicated_exchange_and_keeps_the_same_fold() {
    let op = Collective::AllReduce(DataType::Float32, ReduceOp::Sum);
    assert!(use_replicated_exchange(
        op,
        TWO_RANK_REPLICATED_LIMIT,
        2,
        None
    ));
    assert!(!use_replicated_exchange(
        op,
        TWO_RANK_REPLICATED_LIMIT + 4,
        2,
        None
    ));
    assert!(use_replicated_exchange(
        op,
        REPLICATED_BYTES_PER_RANK / 4,
        5,
        None
    ));
    assert!(!use_replicated_exchange(
        op,
        REPLICATED_BYTES_PER_RANK / 4 + 4,
        5,
        None
    ));
    assert!(!use_replicated_exchange(
        Collective::ReduceScatter(DataType::Float32, ReduceOp::Sum),
        4,
        4,
        None
    ));

    thread::scope(|scope| {
        for (slot, group) in groups(4).into_iter().enumerate() {
            scope.spawn(move || {
                assert!(group.execute(op, &[]).unwrap().is_empty());
                // Sorting contributions by their arrival round would produce
                // different results on some slots with this input.
                let input = [1e20f32, -1e20, 1.0, 2.0][slot].to_ne_bytes();
                for count in [2048, 8192] {
                    let result = group.execute(op, &input.repeat(count)).unwrap();
                    assert_eq!(result, 3.0f32.to_ne_bytes().repeat(count));
                }
            });
        }
    });
}

#[test]
fn replicated_exchange_drains_two_writers_with_small_send_buffers() {
    use std::os::fd::AsRawFd;

    let group = groups(2);
    for (slot, peer) in group.iter().enumerate() {
        let capacity: libc::c_int = 16 * 1024;
        let fd = peer.link(1 - slot).collective.as_raw_fd();
        // The fd is live and capacity is a valid integer socket option.
        let result = unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&capacity as *const libc::c_int).cast(),
                std::mem::size_of_val(&capacity) as libc::socklen_t,
            )
        };
        assert_eq!(result, 0);
    }
    thread::scope(|scope| {
        for (slot, peer) in group.into_iter().enumerate() {
            scope.spawn(move || {
                let value = slot as u8 + 1;
                let result = peer
                    .execute(
                        Collective::AllReduce(DataType::Uint8, ReduceOp::Sum),
                        &vec![value; TWO_RANK_REPLICATED_LIMIT],
                    )
                    .unwrap();
                assert_eq!(result, vec![3; TWO_RANK_REPLICATED_LIMIT]);
                if slot == 1 {
                    thread::sleep(Duration::from_millis(20));
                }
                // The next sharded operation reuses the same collective lane.
                assert_eq!(
                    peer.execute(
                        Collective::ReduceScatter(DataType::Uint8, ReduceOp::Sum),
                        &[value, value],
                    )
                    .unwrap(),
                    [3]
                );
            });
        }
    });
}

#[test]
fn paired_scatter_sends_a_reduced_prefix_before_the_tail_arrives() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let local = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    local.set_nonblocking(true).unwrap();
    let (mut remote, _) = listener.accept().unwrap();
    let timeout = Duration::from_secs(3);
    configure(&remote, timeout).unwrap();
    let block = frame::PIPELINE_BLOCK_BYTES;
    let own = 2 * block + 2;
    let other = 2 * block;
    let mut output = vec![0; own + other];
    let (reduced, peer_reduced) = output.split_at_mut(own);
    let op = Collective::AllReduce(DataType::Float16, ReduceOp::Sum);
    let scatter = op.header(0, own + other, 0);
    let gather = op.header(0, own + other, 1);

    thread::scope(|scope| {
        let pipeline = scope.spawn(|| {
            let mut contribution = vec![0; own];
            frame::ScatterGather {
                scatter_header: scatter,
                gather_header: gather,
                gather_send: reduced,
            }
            .run(
                &mut [frame::ScatterGatherLane::new(
                    1,
                    &local,
                    &vec![7; other],
                    &mut contribution,
                    peer_reduced,
                )],
                timeout,
                &mut Timer::new(false),
                None,
                |start, lanes, result| {
                    let contribution = &lanes[0].contribution()[start..start + result.len()];
                    for (value, target) in contribution.iter().zip(result) {
                        *target = *value + 1;
                    }
                },
            )
            .unwrap();
        });

        frame::write(&remote, &scatter, &vec![2; block]).unwrap();
        let mut contribution = vec![0; other];
        frame::read(&remote, 0, &scatter, &mut contribution).unwrap();
        assert_eq!(contribution, vec![7; other]);
        let mut prefix = vec![0; block];
        frame::read(&remote, 0, &gather, &mut prefix).unwrap();
        assert_eq!(prefix, vec![3; block]);
        remote.write_all(&vec![4; own - block]).unwrap();
        frame::write(&remote, &gather, &vec![9; other]).unwrap();
        let mut tail = vec![0; own - block];
        remote.read_exact(&mut tail).unwrap();
        assert_eq!(tail, vec![5; own - block]);
        pipeline.join().unwrap();
    });
    assert_eq!(&output[..block], vec![3; block]);
    assert_eq!(&output[block..own], vec![5; own - block]);
    assert_eq!(&output[own..], vec![9; other]);
}

#[test]
fn paired_half_pipeline_keeps_uneven_and_nonfinite_sums_in_slot_order() {
    let words = TWO_RANK_REPLICATED_LIMIT / 2 + 1;
    let cases = [
        (
            DataType::Float16,
            [[0x3c01u16, 0x8000, 0x7800], [0x1000u16, 0x8000, 0x7800]],
            [0x7e03u16, 0x7e27],
        ),
        (
            DataType::Bfloat16,
            [[0x3f81u16, 0x8000, 0x7f7f], [0x3b80u16, 0x8000, 0x7f7f]],
            [0x7fc3u16, 0x7fe7],
        ),
    ];
    for (dtype, patterns, nonfinite) in cases {
        let operation = Collective::AllReduce(dtype, ReduceOp::Sum);
        let mut inputs = [vec![0; words * 2], vec![0; words * 2]];
        for ((input, pattern), special) in inputs.iter_mut().zip(patterns).zip(nonfinite) {
            for (i, bytes) in input.chunks_exact_mut(2).enumerate() {
                bytes.copy_from_slice(&pattern[i % pattern.len()].to_ne_bytes());
            }
            input[2 * (words - 1)..].copy_from_slice(&special.to_ne_bytes());
        }
        // The reference chunks are under the size threshold of the SIMD paths.
        let expected: Vec<_> = inputs[0]
            .chunks(256)
            .zip(inputs[1].chunks(256))
            .flat_map(|(left, right)| reduce_slices(ReduceOp::Sum, dtype, &[left, right]))
            .collect();
        thread::scope(|scope| {
            for (peer, input) in groups(2).into_iter().zip(&inputs) {
                let expected = &expected;
                scope.spawn(move || assert_eq!(peer.execute(operation, input).unwrap(), *expected));
            }
        });
    }
}

#[test]
fn sharded_half_pipeline_interoperates_with_a_peer_that_waits_for_scatter() {
    let world = 4;
    let words = world * (MIN_MULTI_PIPELINE_SHARD_BYTES / 2) + 1;
    let cases: [[u16; 4]; 4] = [
        [0x7800, 0x0001, 0xf800, 0x0001],
        [0x8000, 0x8000, 0x8000, 0x8000],
        [0x3c01, 0x1000, 0x0000, 0x0000],
        [0x7801, 0x0002, 0xf801, 0x0003],
    ];
    let mut inputs: Vec<Vec<u8>> = (0..world)
        .map(|slot| {
            (0..words)
                .flat_map(|word| cases[word % cases.len()][slot].to_ne_bytes())
                .collect()
        })
        .collect();
    // Give one slot a nonfinite value after the full blocks have been reduced.
    inputs[2][2 * (words - 1)..].copy_from_slice(&0x7e27u16.to_ne_bytes());
    let collective = Collective::AllReduce(DataType::Float16, ReduceOp::Sum);
    let expected = collective.reduce(&inputs);
    let ranges = shard_ranges(expected.len(), 2, world);
    let scatter = collective.header(0, expected.len(), 0);
    let gather = collective.header(0, expected.len(), 1);
    thread::scope(|scope| {
        for (slot, (group, input)) in groups(world).into_iter().zip(&inputs).enumerate() {
            let expected = &expected;
            let ranges = &ranges;
            scope.spawn(move || {
                if slot == 1 {
                    let mut wire = Timer::new(false);
                    let inputs = group
                        .contributions(&scatter, input, ranges, &mut wire, None)
                        .unwrap();
                    let reduced = collective.reduce(&inputs);
                    let mut actual = vec![0; input.len()];
                    group
                        .gather(
                            &gather,
                            &reduced,
                            &mut actual,
                            ranges.iter().map(Range::len),
                            &mut wire,
                            None,
                        )
                        .unwrap();
                    assert_eq!(actual, *expected);
                } else {
                    assert_eq!(group.execute(collective, input).unwrap(), *expected);
                }
            });
        }
    });
}

#[test]
fn sharded_scatter_returns_a_prefix_once_every_source_has_contributed() {
    exchange_sharded_prefix(false);
}

#[test]
fn sharded_scatter_fails_after_a_peer_disconnects_before_the_tail() {
    exchange_sharded_prefix(true);
}

fn exchange_sharded_prefix(disconnect: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let timeout = Duration::from_secs(3);
    let (local, mut remote): (Vec<_>, Vec<_>) = (0..2)
        .map(|_| {
            let local = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            local.set_nonblocking(true).unwrap();
            let (remote, _) = listener.accept().unwrap();
            configure(&remote, timeout).unwrap();
            (local, remote)
        })
        .unzip();
    let block = frame::PIPELINE_BLOCK_BYTES;
    let own = 2 * block + 2;
    let other = 2 * block;
    let collective = Collective::AllReduce(DataType::Float16, ReduceOp::Sum);
    let scatter_header = collective.header(0, own + 2 * other, 0);
    let gather_header = collective.header(0, own + 2 * other, 1);
    let mut output = vec![0; own];
    thread::scope(|scope| {
        let local = scope.spawn(|| -> io::Result<()> {
            let scatter_send = vec![3; other];
            let mut contributions = [vec![0; own], vec![0; own]];
            let mut gathered = [vec![0; other], vec![0; other]];
            let mut lanes: Vec<_> = local
                .iter()
                .zip(&mut contributions)
                .zip(&mut gathered)
                .enumerate()
                .map(|(index, ((stream, recv), gathered))| {
                    frame::ScatterGatherLane::new(index + 1, stream, &scatter_send, recv, gathered)
                })
                .collect();
            frame::ScatterGather {
                scatter_header,
                gather_header,
                gather_send: &mut output,
            }
            .run(
                &mut lanes,
                timeout,
                &mut Timer::new(false),
                None,
                |start, lanes, result| {
                    for (index, value) in result.iter_mut().enumerate() {
                        *value = lanes[0].contribution()[start + index]
                            + lanes[1].contribution()[start + index];
                    }
                },
            )?;
            assert_eq!(gathered[0], vec![11; other]);
            assert_eq!(gathered[1], vec![12; other]);
            Ok(())
        });
        for (index, peer) in remote.iter().enumerate() {
            frame::write(peer, &scatter_header, &vec![2 + index as u8; block]).unwrap();
            let mut sent = vec![0; other];
            frame::read(peer, 0, &scatter_header, &mut sent).unwrap();
            assert_eq!(sent, vec![3; other]);
        }
        // Neither remote sends its scatter tail until the local prefix arrives.
        for peer in &remote {
            let mut prefix = vec![0; block];
            frame::read(peer, 0, &gather_header, &mut prefix).unwrap();
            assert_eq!(prefix, vec![5; block]);
        }
        if disconnect {
            remote[1].shutdown(Shutdown::Both).unwrap();
            assert_eq!(
                local.join().unwrap().unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
            return;
        }
        for (index, peer) in remote.iter_mut().enumerate() {
            peer.write_all(&vec![6 + index as u8; own - block]).unwrap();
            frame::write(peer, &gather_header, &vec![11 + index as u8; other]).unwrap();
        }
        for peer in &mut remote {
            let mut tail = vec![0; own - block];
            peer.read_exact(&mut tail).unwrap();
            assert_eq!(tail, vec![13; own - block]);
        }
        local.join().unwrap().unwrap();
    });
}

#[test]
fn sharded_exchange_progresses_on_other_links_while_one_peer_waits() {
    fn sockets() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let local = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        local.set_nonblocking(true).unwrap();
        let remote = listener.accept().unwrap().0;
        remote
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        (local, remote)
    }

    let (slow, slow_remote) = sockets();
    let (fast, fast_remote) = sockets();
    let (release, wait) = std::sync::mpsc::channel();
    let op = Collective::ReduceScatter(DataType::Uint8, ReduceOp::Sum);
    let header = op.header(0, 4, 0);

    thread::scope(|scope| {
        scope.spawn(move || {
            let mut input = [0; 2];
            frame::read(&slow_remote, 0, &header, &mut input).unwrap();
            assert_eq!(input, [1, 2]);
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            frame::write(&slow_remote, &header, &[7]).unwrap();
        });
        scope.spawn(move || {
            let mut input = [0];
            frame::read(&fast_remote, 0, &header, &mut input).unwrap();
            assert_eq!(input, [3]);
            frame::write(&fast_remote, &header, &[8]).unwrap();
            release.send(()).unwrap();
        });
        let mut first = [0];
        let mut second = [0];
        frame::exchange_all(
            [
                (1, &slow, &[1, 2][..], first.as_mut_slice()),
                (2, &fast, &[3][..], second.as_mut_slice()),
            ]
            .into_iter(),
            &header,
            Duration::from_secs(3),
            &mut Timer::new(false),
            None,
        )
        .unwrap();
        assert_eq!((first, second), ([7], [8]));
    });
}

#[test]
fn sharded_fp8_allreduce_preserves_uneven_output_ranges() {
    let op = Collective::AllReduceFp8ToF32;
    let count = REPLICATED_BYTES_PER_RANK / 2 + 1;
    let input: Vec<_> = (0..count)
        .map(|index| if index % 2 == 0 { 0x38 } else { 0x40 })
        .collect();
    assert!(!use_replicated_exchange(op, input.len(), 3, None));
    let expected: Vec<_> = (0..count)
        .flat_map(|index| (if index % 2 == 0 { 3f32 } else { 6f32 }).to_ne_bytes())
        .collect();
    thread::scope(|scope| {
        for group in groups(3) {
            let input = &input;
            let expected = &expected;
            scope.spawn(move || assert_eq!(&group.execute(op, input).unwrap(), expected));
        }
    });
}

fn groups_with_timeout(world: usize, timeout: Duration) -> Vec<Arc<PeerGroup>> {
    let (listeners, members) = listeners(world);
    connect_test_groups(listeners, members, timeout)
}

#[cfg(target_os = "linux")]
fn striped_listeners(widths: [usize; 2]) -> (Vec<Listener>, Vec<Endpoint>) {
    let listeners = ["127.0.0.1:0", "127.0.0.2:0"]
        .into_iter()
        .zip(widths)
        .enumerate()
        .map(|(slot, (address, width))| {
            let mut listener = Listener::bind(address.parse().unwrap(), [slot as u8; 16]).unwrap();
            listener.tcp_stripes = width;
            listener
        })
        .collect::<Vec<_>>();
    let endpoints = listeners.iter().map(Listener::endpoint).collect();
    (listeners, endpoints)
}

#[cfg(target_os = "linux")]
fn striped_groups(stripes: usize) -> Vec<Arc<PeerGroup>> {
    let (listeners, endpoints) = striped_listeners([stripes; 2]);
    let groups = connect_test_groups(listeners, endpoints, Duration::from_secs(8));
    for group in &groups {
        assert_eq!(group.link(1 - group.slot).stripes.len(), stripes - 1);
    }
    groups
}

#[cfg(target_os = "linux")]
#[test]
fn tcp_stripe_count_must_match_at_bootstrap() {
    for widths in [[1, 2], [4, 2]] {
        let (mut listeners, endpoints) = striped_listeners(widths);
        let right = listeners.pop().unwrap();
        let left = listeners.pop().unwrap();
        thread::scope(|scope| {
            let timeout = Duration::from_secs(2);
            let left_endpoints = endpoints.clone();
            let dialer = scope.spawn(move || left.connect(0, left_endpoints, timeout));
            assert!(right.connect(1, endpoints, timeout).is_err());
            assert!(dialer.join().unwrap().is_err());
        });
    }
}

#[cfg(target_os = "linux")]
#[test]
fn striped_tcp_keeps_tensor_order_and_shares_one_collective_sequence() {
    let op = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
    for stripes in [2, 4] {
        thread::scope(|scope| {
            for group in striped_groups(stripes) {
                scope.spawn(move || {
                    for words in [5, striped::MIN_STRIPED_BYTES / 2 + 3, 7] {
                        let inputs = |offset, multiplier| {
                            (0..words)
                                .flat_map(|index| {
                                    let scalar =
                                        ((index / 97 + index % 11) % 32) * multiplier + offset;
                                    half::bf16::from_f32(scalar as f32).to_bits().to_ne_bytes()
                                })
                                .collect::<Vec<_>>()
                        };
                        assert_eq!(
                            group.execute(op, &inputs(group.slot, 1)).unwrap(),
                            inputs(1, 2)
                        );
                    }
                    assert_eq!(group.order.lock().unwrap().completed, 3);
                });
            }
        });
    }
}

#[cfg(target_os = "linux")]
fn direct_striped_groups() -> Vec<Arc<PeerGroup>> {
    let (mut listeners, endpoints) = striped_listeners([3, 3]);
    for listener in &mut listeners {
        listener.direct_tcp_stripes = 4;
    }
    connect_test_groups(listeners, endpoints, Duration::from_secs(8))
}

#[cfg(target_os = "linux")]
#[test]
fn direct_tcp_stripes_preserve_bidirectional_fifo_and_collectives() {
    thread::scope(|scope| {
        for group in direct_striped_groups() {
            scope.spawn(move || {
                let other = 1 - group.slot;
                assert_eq!(group.link(other).direct_stripes.len(), 3);
                assert_eq!(group.link(other).stripes.len(), 2);
                let count = MIN_DIRECT_STRIPE_BYTES + 7;
                let pattern = |slot| {
                    (0..count)
                        .map(|i| (i * 19 + (i / 1021) + slot * 13) as u8)
                        .collect::<Vec<_>>()
                };
                group.send_metadata(other, vec![group.slot as u8]).unwrap();
                group
                    .send(other, DataType::Uint8, pattern(group.slot))
                    .unwrap();
                group.send(other, DataType::Uint8, vec![77; 13]).unwrap();
                let reduce = Collective::AllReduce(DataType::Uint8, ReduceOp::Sum);
                assert_eq!(group.execute(reduce, &[1, 2, 3]).unwrap(), [2, 4, 6]);
                assert_eq!(group.recv_metadata(other).unwrap(), [other as u8]);
                assert_eq!(
                    group.recv(other, DataType::Uint8, count).unwrap(),
                    pattern(other)
                );
                assert_eq!(group.recv(other, DataType::Uint8, 13).unwrap(), [77; 13]);
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn striped_direct_disconnect_leaves_destination_untouched() {
    let peers = direct_striped_groups();
    let count = MIN_DIRECT_STRIPE_BYTES + 7;
    let link = peers[0].link(1);
    let mut direct = &link.direct;
    direct
        .write_all(&direct_header(DataType::Uint8 as u8, count))
        .unwrap();
    direct.write_all(&[7; 8192]).unwrap();
    link.direct_stripes[0].shutdown(Shutdown::Both).unwrap();

    let mut comm = Comm::with_peers(peers[1].clone(), 1, 2, 1, Box::new(HostDevice));
    let mut output = vec![219u8; count];
    assert_eq!(
        ncclRecv(
            output.as_mut_ptr().cast(),
            count,
            DataType::Uint8 as i32,
            0,
            &mut comm,
            7 as *mut c_void,
        ),
        NCCL_INVALID_USAGE
    );
    let mut async_error = NCCL_SUCCESS;
    assert_eq!(
        ncclCommGetAsyncError(&mut comm, &mut async_error),
        NCCL_SUCCESS
    );
    assert_eq!(async_error, NCCL_REMOTE_ERROR);
    assert!(peers[1].is_failed());
    assert!(output.iter().all(|byte| *byte == 219));
}

#[cfg(target_os = "linux")]
#[test]
fn direct_tcp_stripe_count_must_match_at_bootstrap() {
    let (mut listeners, endpoints) = striped_listeners([1, 1]);
    listeners[0].direct_tcp_stripes = 4;
    let right = listeners.pop().unwrap();
    let left = listeners.pop().unwrap();
    thread::scope(|scope| {
        let timeout = Duration::from_secs(2);
        let left_members = endpoints.clone();
        let dialer = scope.spawn(move || left.connect(0, left_members, timeout));
        assert!(right.connect(1, endpoints, timeout).is_err());
        assert!(dialer.join().unwrap().is_err());
    });
}

#[test]
fn four_peer_bf16_pipeline_reduces_in_slot_order_with_an_uneven_tail() {
    let operation = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
    let count = MIN_MULTI_PIPELINE_SHARD_BYTES * 4 / 2 + 3;
    let inputs = [0x5380u16, 0x3f80, 0xd380, 0x4000];
    // In FP32 this order drops the small addend before the large values cancel.
    let expected = 0x4000u16.to_ne_bytes().repeat(count);
    assert!(!use_replicated_exchange(operation, expected.len(), 4, None));
    thread::scope(|scope| {
        for group in groups(4) {
            assert!(group.use_tcp_pipeline());
            let input = inputs[group.slot].to_ne_bytes().repeat(count);
            let expected = &expected;
            scope.spawn(move || {
                assert_eq!(&group.execute(operation, &input).unwrap(), expected);
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn striped_tcp_reuses_budgeted_scratch_with_a_peer_that_does_not_cache() {
    const STAGING_BYTES: usize = 16 * 1024 * 1024;
    let (mut listeners, endpoints) = striped_listeners([2, 2]);
    listeners[0].reuse_stripe_scratch = true;
    listeners[1].reuse_stripe_scratch = false;
    for listener in &mut listeners {
        listener.staging_ceiling = STAGING_BYTES;
    }
    let groups = connect_test_groups(listeners, endpoints, Duration::from_secs(8));
    thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                let op = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
                assert_eq!(
                    group.link(1 - group.slot).reuse_stripe_scratch,
                    group.slot == 0
                );
                for (round, extra) in [40001, 3, 287].into_iter().enumerate() {
                    let count = striped::MIN_STRIPED_BYTES / 2 + extra;
                    let value = (round * 3 + group.slot + 1) as f32;
                    let bytes = half::bf16::from_f32(value).to_bits().to_ne_bytes();
                    let input = bytes.repeat(count);
                    let expected = half::bf16::from_f32((6 * round + 3) as f32)
                        .to_bits()
                        .to_ne_bytes();
                    let result = group.execute(op, &input).unwrap();
                    assert_eq!(result.len(), input.len());
                    assert!(result.chunks_exact(2).all(|word| word == expected));
                }
                assert!(group.requests.admit(STAGING_BYTES).is_some());
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn blocking_peer_input_staging_keeps_in_place_results_correct() {
    const BYTES: usize = 8 * 1024 * 1024;
    let (mut listeners, endpoints) = striped_listeners([2, 2]);
    for listener in &mut listeners {
        listener.staging_ceiling = BYTES;
    }
    let groups = connect_test_groups(listeners, endpoints, Duration::from_secs(8));
    thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                let slot = group.slot;
                let count = BYTES / 2;
                let mut comm = Comm::with_peers(group, slot, 2, slot, Box::new(HostDevice));
                let mut tensor = vec![0u16; count];
                for round in 0..3 {
                    let input = half::bf16::from_f32((round * 3 + slot + 1) as f32).to_bits();
                    let expected = half::bf16::from_f32((round * 6 + 3) as f32).to_bits();
                    tensor.fill(input);
                    let pointer = tensor.as_mut_ptr();
                    assert_eq!(
                        ncclAllReduce(
                            pointer.cast(),
                            pointer.cast(),
                            count,
                            DataType::Bfloat16 as i32,
                            ReduceOp::Sum as i32,
                            &mut comm,
                            7 as *mut c_void,
                        ),
                        NCCL_SUCCESS
                    );
                    assert!(tensor.iter().all(|value| *value == expected));
                }
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn closed_tcp_stripe_rejects_the_collective_without_publishing_a_prefix() {
    let groups = striped_groups(4);
    let healthy = striped_groups(2);
    groups[0].link(1).stripes[1]
        .shutdown(Shutdown::Both)
        .unwrap();
    thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                let count = striped::MIN_STRIPED_BYTES / 2;
                let input = vec![0x3f80u16; count];
                let mut target = vec![0xbeefu16; count];
                let slot = group.slot;
                let mut comm = Comm::with_peers(group, slot, 2, slot, Box::new(HostDevice));
                let status = ncclAllReduce(
                    input.as_ptr().cast(),
                    target.as_mut_ptr().cast(),
                    count,
                    DataType::Bfloat16 as i32,
                    ReduceOp::Sum as i32,
                    &mut comm,
                    7 as *mut c_void,
                );
                assert_ne!(status, NCCL_SUCCESS);
                assert!(target.iter().all(|word| *word == 0xbeef));
                let mut asynchronous = NCCL_SUCCESS;
                assert_eq!(
                    ncclCommGetAsyncError(&comm, &mut asynchronous),
                    NCCL_SUCCESS
                );
                assert_eq!(asynchronous, NCCL_REMOTE_ERROR);
            });
        }
        for group in healthy {
            scope.spawn(move || {
                let op = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
                let source = 0x3f80u16
                    .to_ne_bytes()
                    .repeat(striped::MIN_STRIPED_BYTES / 2);
                let output = group.execute(op, &source).unwrap();
                assert_eq!(output.len(), source.len());
                assert!(
                    output
                        .chunks_exact(2)
                        .all(|word| word == 0x4000u16.to_ne_bytes())
                );
            });
        }
    });
}

#[cfg(all(target_os = "linux", feature = "rdma"))]
#[test]
#[ignore = "requires a usable verbs port and PLAIT_NCCL_PEER_RDMA=1"]
fn rdma_collective_cancels_when_its_tcp_connection_closes() {
    let peers = groups_with_timeout(2, Duration::from_secs(4));
    assert!(peers.iter().all(|group| group.has_rdma));
    let healthy = groups(2);
    assert!(healthy.iter().all(|group| group.has_rdma));
    let left = &peers[0];
    let right = &peers[1];
    let lane = right.link(0).rdma.as_ref().unwrap();
    let mut output = [-99i32; 4];
    let result = thread::scope(|scope| {
        let call = scope.spawn(|| {
            let mut comm = Comm::with_peers(right.clone(), 1, 2, 0, Box::new(HostDevice));
            let input = [1i32; 4];
            let result = ncclAllReduce(
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                input.len(),
                DataType::Int32 as i32,
                ReduceOp::Sum as i32,
                &mut comm,
                7 as *mut c_void,
            );
            let ended = Instant::now();
            let error = unsafe { std::ffi::CStr::from_ptr(crate::ncclGetLastError(&comm)) };
            let error = error.to_string_lossy().into_owned();
            let mut status = NCCL_SUCCESS;
            assert_eq!(ncclCommGetAsyncError(&comm, &mut status), NCCL_SUCCESS);
            assert_eq!(status, NCCL_REMOTE_ERROR);
            (result, error, ended)
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !lane
            .with_messages(|messages| Ok(messages.sending()))
            .unwrap()
        {
            assert!(Instant::now() < deadline, "RDMA SEND was not posted");
            thread::yield_now();
        }
        // Close the authorizing connection but keep the remote QP live.
        let closed_at = Instant::now();
        left.link(1).collective.shutdown(Shutdown::Both).unwrap();
        let (result, error, completed_at) = call.join().unwrap();
        (result, error, completed_at.duration_since(closed_at))
    });

    assert_eq!(output, [-99; 4]);
    assert!(
        left.link(1)
            .rdma
            .as_ref()
            .unwrap()
            .with_messages(|_| Ok(()))
            .is_ok()
    );
    let operation = Collective::AllReduce(DataType::Int32, ReduceOp::Sum);
    assert!(right.execute(operation, &1i32.to_ne_bytes()).is_err());
    thread::scope(|scope| {
        for group in healthy {
            scope.spawn(move || {
                assert_eq!(
                    group.execute(operation, &3i32.to_ne_bytes()).unwrap(),
                    6i32.to_ne_bytes()
                );
            });
        }
    });
    let (status, error, elapsed) = result;
    eprintln!("physical RDMA closure: status={status}, error={error}, elapsed={elapsed:?}");
    assert_ne!(status, NCCL_SUCCESS);
    assert!(error.contains("RDMA peer connection closed"), "{error}");
    assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
}

fn connect_test_groups(
    listeners: Vec<Listener>,
    members: Vec<Endpoint>,
    timeout: Duration,
) -> Vec<Arc<PeerGroup>> {
    thread::scope(|scope| {
        let jobs: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(slot, listener)| {
                let members = members.clone();
                scope.spawn(move || listener.connect(slot, members, timeout).unwrap())
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    })
}

#[cfg(target_os = "linux")]
fn local_groups(world: usize, ceiling: impl Fn(usize) -> usize) -> Vec<Arc<PeerGroup>> {
    let (mut listeners, members) = listeners(world);
    for (slot, listener) in listeners.iter_mut().enumerate() {
        listener.local_shm = true;
        listener.staging_ceiling = ceiling(slot);
    }
    connect_test_groups(listeners, members, Duration::from_secs(3))
}

#[cfg(target_os = "linux")]
#[test]
fn local_collectives_preserve_sequence_through_payload_and_socket_operations() {
    let world = 4;
    let groups = local_groups(world, |_| usize::MAX);
    assert!(groups.iter().all(|group| group.local.is_some()));
    thread::scope(|scope| {
        for (slot, group) in groups.into_iter().enumerate() {
            scope.spawn(move || {
                for sequence in 0..256 {
                    if sequence % 3 == 0 {
                        let op = Collective::AllGather(DataType::Uint8);
                        assert_eq!(group.execute(op, &[slot as u8]).unwrap(), [0, 1, 2, 3]);
                    } else {
                        let op = Collective::AllReduce(DataType::Uint32, ReduceOp::Sum);
                        let value = (sequence + slot) as u32;
                        let total = (world * sequence + 6) as u32;
                        let result = group.execute(op, &value.to_ne_bytes()).unwrap();
                        assert_eq!(result, total.to_ne_bytes());
                    }
                }
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn local_negotiation_agrees_to_fallback_when_one_grant_cannot_fit() {
    let groups = local_groups(2, |slot| if slot == 0 { usize::MAX } else { 0 });
    assert!(groups.iter().all(|group| group.local.is_none()));
    thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                let op = Collective::AllReduce(DataType::Uint8, ReduceOp::Sum);
                assert_eq!(group.execute(op, &[2]).unwrap(), [4]);
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn local_large_host_sum_alternates_banks_and_respects_the_staging_budget() {
    let large_slot = 2 * local::SLOT_BYTES;
    let payload_sizes = [large_slot, large_slot + 2, large_slot - 2, large_slot];
    for (budget, expected_slot) in [
        (usize::MAX, large_slot),
        (5 * local::SLOT_BYTES, local::SLOT_BYTES),
    ] {
        let (mut listeners, members) = listeners(2);
        for listener in &mut listeners {
            listener.local_shm = true;
            listener.local_shm_bytes = large_slot;
            listener.staging_ceiling = budget;
        }
        let groups = connect_test_groups(listeners, members, Duration::from_secs(3));
        assert!(groups.iter().all(|group| {
            group.local.as_ref().map(local::Arena::slot_bytes) == Some(expected_slot)
        }));
        thread::scope(|scope| {
            for (slot, group) in groups.into_iter().enumerate() {
                scope.spawn(move || {
                    for (sequence, bytes) in payload_sizes.into_iter().enumerate() {
                        let value = half::bf16::from_f32((sequence + slot + 1) as f32);
                        let total = half::bf16::from_f32((2 * sequence + 3) as f32);
                        let input = value.to_bits().to_ne_bytes().repeat(bytes / 2);
                        let op = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
                        let result = group.execute(op, &input).unwrap();
                        assert_eq!(result, total.to_bits().to_ne_bytes().repeat(bytes / 2));
                    }
                });
            }
        });
    }
}

#[cfg(target_os = "linux")]
#[test]
fn device_negotiation_falls_back_without_a_local_device_runtime() {
    let (mut listeners, members) = listeners(3);
    for listener in &mut listeners {
        listener.local_ipc = true;
    }
    let groups = connect_test_groups(listeners, members, Duration::from_secs(3));
    assert!(
        groups
            .iter()
            .all(|group| group.device_lane.is_none() && group.local.is_none())
    );
    thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                let op = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
                let one = 0x3f80u16.to_ne_bytes();
                assert_eq!(group.execute(op, &one).unwrap(), 0x4040u16.to_ne_bytes());
            });
        }
    });
}

#[cfg(target_os = "linux")]
#[test]
fn local_descriptor_mismatch_fences_the_group_across_routes() {
    let groups = local_groups(2, |_| usize::MAX);
    assert!(groups.iter().all(|group| group.local.is_some()));
    thread::scope(|scope| {
        let jobs: Vec<_> = groups
            .into_iter()
            .enumerate()
            .map(|(slot, group)| {
                scope.spawn(move || {
                    let op = if slot == 0 {
                        Collective::AllGather(DataType::Uint8)
                    } else {
                        Collective::AllReduce(DataType::Uint8, ReduceOp::Sum)
                    };
                    let error = group.execute(op, &[1]).unwrap_err();
                    assert!(group.is_failed());
                    assert!(group.execute(op, &[1]).is_err());
                    error.to_string()
                })
            })
            .collect();
        let errors: Vec<_> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
        assert!(
            errors
                .iter()
                .any(|error| error.contains("different collective descriptors"))
        );
    });
}

#[cfg(target_os = "linux")]
#[test]
fn local_wait_detects_a_dead_socket_without_an_abort_publication() {
    let groups = local_groups(2, |_| usize::MAX);
    assert!(groups.iter().all(|group| group.local.is_some()));
    groups[1]
        .link(0)
        .collective
        .shutdown(Shutdown::Both)
        .unwrap();
    let entered = Instant::now();
    let op = Collective::AllReduce(DataType::Uint8, ReduceOp::Sum);
    let error = groups[0].execute(op, &[1]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
    assert!(entered.elapsed() < Duration::from_secs(1));
    assert!(groups[1].is_failed());
}

#[cfg(target_os = "linux")]
#[test]
fn early_input_watcher_cancels_a_group_without_a_host_collective_wait() {
    let groups = local_groups(2, |_| usize::MAX);
    let survivor = &groups[0];
    local::watch_early_input(survivor).unwrap();
    groups[1]
        .link(0)
        .collective
        .shutdown(Shutdown::Both)
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    while !survivor.failed.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    assert!(survivor.live().is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn different_device_bank_sizes_are_rejected_during_group_setup() {
    let (mut listeners, members) = listeners(2);
    let mut right = listeners.pop().unwrap();
    let mut left = listeners.pop().unwrap();
    left.local_ipc = true;
    right.local_ipc = true;
    right.local_ipc_bytes = left.local_ipc_bytes + 64 * 1024;
    thread::scope(|scope| {
        let timeout = Duration::from_secs(2);
        let other_members = members.clone();
        let left = scope.spawn(move || left.connect(0, other_members, timeout));
        assert!(right.connect(1, members, timeout).is_err());
        assert!(left.join().unwrap().is_err());
    });
}

#[cfg(target_os = "linux")]
#[test]
fn reduced_barrier_rejects_old_publication_and_detects_a_peer_exit() {
    let groups = local_groups(2, |_| usize::MAX);
    let operation = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
    thread::scope(|scope| {
        for group in &groups {
            scope.spawn(move || {
                let arena = group.local.as_ref().unwrap();
                for expected in 0..=2 {
                    let sequence = group.reserve(Ok).unwrap();
                    assert_eq!(sequence, expected);
                    let result = group.execute_in_order(
                        sequence,
                        || Ok(()),
                        || {
                            let mut wire = Timer::new(false);
                            let (_, route) = arena.arrive(
                                group,
                                sequence,
                                operation.header(sequence, 1024, 0),
                                local::Route::Device,
                                None,
                                &mut wire,
                            )?;
                            assert!(route == local::Route::Device);
                            match (sequence, group.slot()) {
                                (2, 1) => group.link(0).collective.shutdown(Shutdown::Both),
                                (0 | 2, _) => {
                                    arena.collect_reduced(group, sequence, 0, true, |peer| {
                                        assert!(sequence != 2 || peer == group.slot());
                                        Ok(())
                                    })
                                }
                                _ => Ok(()),
                            }
                        },
                    );
                    if sequence == 2 && group.slot() == 0 {
                        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::ConnectionAborted);
                    } else {
                        result.unwrap();
                    }
                }
            });
        }
    });
    assert!(groups[0].is_failed() && groups[1].is_failed());
}

#[cfg(target_os = "linux")]
#[test]
fn ready_gather_copies_a_remote_shard_before_another_peer_publishes() {
    let groups = local_groups(3, |_| usize::MAX);
    let (seen_remote, start_last) = std::sync::mpsc::channel();
    let mut start_last = Some(start_last);
    let started_last = AtomicBool::new(false);
    thread::scope(|scope| {
        for group in &groups {
            let seen_remote = seen_remote.clone();
            let started_last = &started_last;
            let start_last = if group.slot() == 2 {
                start_last.take()
            } else {
                None
            };
            scope.spawn(move || {
                let arena = group.local.as_ref().unwrap();
                let operation = Collective::AllReduce(DataType::Bfloat16, ReduceOp::Sum);
                for expected in 0..3 {
                    let sequence = group.reserve(Ok).unwrap();
                    assert_eq!(sequence, expected);
                    group
                        .execute_in_order(
                            sequence,
                            || Ok(()),
                            || {
                                let (_, route) = arena.arrive(
                                    group,
                                    sequence,
                                    operation.header(sequence, 1024, 0),
                                    local::Route::Device,
                                    None,
                                    &mut Timer::new(false),
                                )?;
                                assert!(route == local::Route::Device);
                                if sequence == 2
                                    && let Some(start_last) = &start_last
                                {
                                    start_last.recv_timeout(Duration::from_secs(2)).unwrap();
                                    started_last.store(true, Ordering::Release);
                                }
                                let mut seen = Vec::new();
                                arena.collect_reduced(group, sequence, 1, true, |peer| {
                                    seen.push(peer);
                                    if sequence == 2 && group.slot() == 0 {
                                        if peer == 1 {
                                            assert!(!started_last.load(Ordering::Acquire));
                                            seen_remote.send(()).unwrap();
                                        }
                                        if peer == 2 {
                                            assert!(started_last.load(Ordering::Acquire));
                                        }
                                    }
                                    Ok(())
                                })?;
                                assert_eq!(seen, [1, 2, 0]);
                                Ok(())
                            },
                        )
                        .unwrap();
                }
            });
        }
    });
}

#[test]
fn a_stalled_peer_times_out_while_another_group_runs() {
    let mut stalled = groups(2);
    let sleeping = stalled.pop().unwrap();
    let mut waiting = stalled.pop().unwrap();
    Arc::get_mut(&mut waiting).unwrap().timeout = Duration::from_millis(350);
    let healthy = groups(2);
    let op = Collective::AllReduce(DataType::Uint8, ReduceOp::Sum);
    thread::scope(|scope| {
        let stalled = scope.spawn(|| {
            let error = waiting.execute(op, &[1]).unwrap_err();
            assert!(matches!(
                error.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ));
            assert!(waiting.execute(op, &[1]).is_err());
        });
        for group in healthy {
            scope.spawn(move || assert_eq!(group.execute(op, &[3]).unwrap(), [6]));
        }
        stalled.join().unwrap();
    });
    drop(sleeping);
}

struct HostDevice;

impl DeviceRuntime for HostDevice {
    fn copy_host_to_device(&self, target: u64, source: &[u8]) -> Result<(), BackendError> {
        unsafe {
            source
                .as_ptr()
                .copy_to_nonoverlapping(target as *mut u8, source.len())
        };
        Ok(())
    }

    fn copy_device_to_host(&self, source: u64, target: &mut [u8]) -> Result<(), BackendError> {
        unsafe { (source as *const u8).copy_to_nonoverlapping(target.as_mut_ptr(), target.len()) };
        Ok(())
    }

    fn synchronize_stream(&self, stream: u64) -> Result<(), BackendError> {
        assert_eq!(stream, 7);
        Ok(())
    }
}

#[test]
fn collectives_use_public_entry_points_with_odd_and_uneven_groups() {
    for world in [1, 2, 3, 4, 8, 16] {
        thread::scope(|scope| {
            for (slot, group) in groups(world).into_iter().enumerate() {
                scope.spawn(move || {
                    let mut comm = Comm::with_peers(group, slot, world, slot, Box::new(HostDevice));
                    let stream = 7 as *mut c_void;
                    let dtype = DataType::Int32 as i32;
                    let sum = ReduceOp::Sum as i32;
                    let slot = slot as i32;
                    let input = [slot, slot + 1, slot + 2, slot + 3, slot + 4];
                    let send = input.as_ptr().cast();
                    let mut reduced = [0; 5];
                    let result = ncclAllReduce(
                        send,
                        reduced.as_mut_ptr().cast(),
                        5,
                        dtype,
                        sum,
                        &mut comm,
                        stream,
                    );
                    assert_eq!(result, NCCL_SUCCESS);
                    let offset: i32 = (0..world as i32).sum();
                    assert_eq!(
                        reduced,
                        std::array::from_fn(|i| offset + (i * world) as i32)
                    );

                    let mut gathered = vec![0i32; world * 5];
                    let result = ncclAllGather(
                        send,
                        gathered.as_mut_ptr().cast(),
                        5,
                        dtype,
                        &mut comm,
                        stream,
                    );
                    assert_eq!(result, NCCL_SUCCESS);
                    for (sender, payload) in gathered.chunks_exact(5).enumerate() {
                        assert_eq!(
                            payload,
                            std::array::from_fn::<_, 5, _>(|i| (sender + i) as i32)
                        );
                    }

                    let input = (0..world as i32).map(|i| i + slot).collect::<Vec<_>>();
                    let mut shard = 0i32;
                    let result = ncclReduceScatter(
                        input.as_ptr().cast(),
                        (&mut shard as *mut i32).cast(),
                        1,
                        dtype,
                        sum,
                        &mut comm,
                        stream,
                    );
                    assert_eq!(result, NCCL_SUCCESS);
                    assert_eq!(shard, offset + slot * world as i32);

                    let root = world as i32 - 1;
                    let mut broadcast = [0; 5];
                    let source = if slot == root { send } else { std::ptr::null() };
                    let result = ncclBroadcast(
                        source,
                        broadcast.as_mut_ptr().cast(),
                        5,
                        dtype,
                        root,
                        &mut comm,
                        stream,
                    );
                    assert_eq!(result, NCCL_SUCCESS);
                    assert_eq!(broadcast, std::array::from_fn(|i| root + i as i32));

                    let mut result_at_root = [0; 5];
                    let dest = if slot == root {
                        result_at_root.as_mut_ptr().cast()
                    } else {
                        std::ptr::null_mut()
                    };
                    let result = ncclReduce(send, dest, 5, dtype, sum, root, &mut comm, stream);
                    assert_eq!(result, NCCL_SUCCESS);
                    if slot == root {
                        assert_eq!(result_at_root, reduced);
                    }
                });
            }
        });
    }
}

#[test]
fn simultaneous_sends_bypass_the_idle_participant() {
    let mut group = groups(3);
    let idle = group.remove(0);
    let completed = std::sync::Barrier::new(2);
    thread::scope(|scope| {
        for (index, group) in group.into_iter().enumerate() {
            let completed = &completed;
            scope.spawn(move || {
                let local = index + 1;
                let peer = 3 - local;
                let mut comm = Comm::with_peers(group, local, 3, local, Box::new(HostDevice));
                let outgoing = vec![local as u8; 4 * 1024 * 1024];
                let dtype = DataType::Uint8 as i32;
                let stream = 7 as *mut c_void;
                let sent = ncclSend(
                    outgoing.as_ptr().cast(),
                    outgoing.len(),
                    dtype,
                    peer as i32,
                    &mut comm,
                    stream,
                );
                assert_eq!(sent, NCCL_SUCCESS);
                let mut incoming = vec![0u8; outgoing.len()];
                let received = ncclRecv(
                    incoming.as_mut_ptr().cast(),
                    incoming.len(),
                    dtype,
                    peer as i32,
                    &mut comm,
                    stream,
                );
                assert_eq!(received, NCCL_SUCCESS);
                assert!(incoming.iter().all(|item| *item == peer as u8));
                completed.wait();
            });
        }
    });
    drop(idle);
}

#[test]
fn rank_zero_loss_isolated_to_its_communicator() {
    let mut failed = groups(3);
    drop(failed.remove(0));
    // A distinct communicator reuses the slots but has independent sockets.
    let healthy = groups(3);
    let op = Collective::AllReduce(DataType::Int8, ReduceOp::Sum);
    thread::scope(|scope| {
        for group in failed {
            scope.spawn(move || {
                assert!(group.execute(op, &[3]).is_err());
                assert_eq!(
                    group.execute(op, &[3]).unwrap_err().to_string(),
                    "peer communicator has failed"
                );
            });
        }
        for group in healthy {
            scope.spawn(move || {
                assert_eq!(group.execute(op, &[2]).unwrap(), [6]);
                assert_eq!(group.execute(op, &[1, 3]).unwrap(), [3, 9]);
            });
        }
    });
}

#[test]
fn mismatched_collectives_fail_before_any_payload_is_delivered() {
    let group = groups(2);
    thread::scope(|scope| {
        let jobs: Vec<_> = group
            .into_iter()
            .enumerate()
            .map(|(slot, group)| {
                scope.spawn(move || {
                    let op = if slot == 0 {
                        Collective::AllGather(DataType::Uint8)
                    } else {
                        Collective::AllReduce(DataType::Uint8, ReduceOp::Sum)
                    };
                    let error = group.execute(op, &[1]).unwrap_err();
                    assert!(group.execute(op, &[1]).is_err());
                    error.to_string()
                })
            })
            .collect();
        let errors: Vec<_> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
        assert!(
            errors
                .iter()
                .any(|error| error.contains("different collective descriptor"))
        );
    });
}

#[test]
fn a_stale_endpoint_ticket_cannot_join() {
    let (mut listeners, members) = listeners(2);
    let right = listeners.pop().unwrap();
    let left = listeners.pop().unwrap();
    let mut stale = members.clone();
    stale[1].ticket = [7; 16];
    thread::scope(|scope| {
        let timeout = Duration::from_secs(2);
        let left = scope.spawn(move || left.connect(0, stale, timeout).is_err());
        assert!(right.connect(1, members, timeout).is_err());
        assert!(left.join().unwrap());
    });
}

#[test]
fn participants_reject_partial_membership_views() {
    let (mut listeners, mut members) = listeners(3);
    // The two live participants have valid endpoint tickets but disagree
    // about whether another participant belongs to this group.
    let _unused = listeners.pop().unwrap();
    let right = listeners.pop().unwrap();
    let left = listeners.pop().unwrap();
    let full = members.clone();
    members.pop();
    thread::scope(|scope| {
        let timeout = Duration::from_secs(2);
        let short = scope.spawn(move || left.connect(0, members, timeout).is_err());
        assert!(right.connect(1, full, timeout).is_err());
        assert!(short.join().unwrap());
    });
}

fn rankless_listeners(
    version: GroupVersion,
    devices: &[DeviceId],
) -> (Vec<RanklessListener>, Vec<RanklessMember>) {
    let listeners: Vec<_> = devices
        .iter()
        .enumerate()
        .map(|(index, &device)| {
            RanklessListener::bind(
                "127.0.0.1:0".parse().unwrap(),
                [index as u8; 16],
                plait_core::group::WorkerGrant {
                    version,
                    device,
                    incarnation: 1,
                    fence: version.epoch,
                },
            )
            .unwrap()
        })
        .collect();
    let members = listeners.iter().map(RanklessListener::member).collect();
    (listeners, members)
}

fn rankless_comms(
    version: GroupVersion,
    devices: &[DeviceId],
    order: Option<&[DeviceId]>,
) -> Vec<RanklessComm> {
    let (listeners, members) = rankless_listeners(version, devices);
    thread::scope(|scope| {
        let jobs: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(index, listener)| {
                let mut members = members.clone();
                members.rotate_left(index);
                scope.spawn(move || {
                    Comm::connect_rankless_with_runtime(
                        listener,
                        members,
                        order,
                        devices[index].ordinal as usize,
                        Box::new(HostDevice),
                        Duration::from_secs(2),
                        Duration::from_secs(2),
                    )
                    .unwrap()
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    })
}

#[test]
fn explicit_slot_layout_preserves_engine_allgather_order() {
    let [a, b, c] = [1, 2, 3].map(|id| DeviceId::new(NodeId::from_bytes([id; 16]), 0));
    let version = GroupVersion {
        group: GroupId(NodeId::derive("slot layout")),
        epoch: 1,
    };
    let peers = rankless_comms(version, &[a, b, c], Some(&[c, a, b]));
    thread::scope(|scope| {
        for (peer, value) in peers.iter().zip([10i32, 20, 30]) {
            scope.spawn(move || {
                assert_eq!(peer.peer_slot(c), Some(0));
                assert_eq!(peer.peer_slot(a), Some(1));
                assert_eq!(peer.peer_slot(b), Some(2));
                let mut output = [0i32; 3];
                assert_eq!(
                    ncclAllGather(
                        std::ptr::from_ref(&value).cast(),
                        output.as_mut_ptr().cast(),
                        1,
                        DataType::Int32 as i32,
                        peer.as_ptr(),
                        7 as *mut c_void,
                    ),
                    NCCL_SUCCESS
                );
                assert_eq!(output, [30, 10, 20]);
            });
        }
    });
}

#[test]
fn different_slot_orders_cannot_connect_with_the_same_grants() {
    let devices = [1, 2].map(|id| DeviceId::new(NodeId::from_bytes([id; 16]), 0));
    let version = GroupVersion {
        group: GroupId(NodeId::derive("slot mismatch")),
        epoch: 1,
    };
    let (mut listeners, members) = rankless_listeners(version, &devices);
    let right = listeners.pop().unwrap();
    let left = listeners.pop().unwrap();
    thread::scope(|scope| {
        let timeout = Duration::from_millis(500);
        let left_members = members.clone();
        let dialer =
            scope.spawn(move || left.connect(left_members, None, timeout, timeout).is_err());
        let reversed = [devices[1], devices[0]];
        assert!(
            right
                .connect(members, Some(&reversed), timeout, timeout)
                .is_err()
        );
        assert!(dialer.join().unwrap());
    });
}

#[test]
fn explicit_replicated_egress_limit_must_match_on_both_peers() {
    let devices = [1, 2].map(|id| DeviceId::new(NodeId::from_bytes([id; 16]), 0));
    let version = GroupVersion {
        group: GroupId(NodeId::derive("egress limit agreement")),
        epoch: 1,
    };
    for other in [None, Some(0), Some(384 * 1024)] {
        let (mut listeners, members) = rankless_listeners(version, &devices);
        let mut right = listeners.pop().unwrap();
        let mut left = listeners.pop().unwrap();
        let limit = 384 * 1024;
        left.set_replicated_egress_bytes(limit);
        if let Some(limit) = other {
            right.set_replicated_egress_bytes(limit);
        }
        thread::scope(|scope| {
            let timeout = Duration::from_secs(2);
            let left_members = members.clone();
            let dialer = scope.spawn(move || left.connect(left_members, None, timeout, timeout));
            let right = right.connect(members, None, timeout, timeout);
            for group in [dialer.join().unwrap(), right] {
                assert_eq!(group.is_ok(), other == Some(limit));
                if let Ok(group) = group {
                    assert_eq!(group.replicated_egress_bytes, Some(limit));
                }
            }
        });
    }
}

#[test]
fn hosted_peer_handshake_binds_explicit_zero_and_nonzero_egress() {
    for (left_limit, right_limit) in [
        (None, None),
        (Some(0), None),
        (Some(0), Some(0)),
        (Some(0), Some(1)),
        (Some(1), Some(1)),
    ] {
        let (mut listeners, members) = listeners(2);
        let mut right = listeners.pop().unwrap();
        let mut left = listeners.pop().unwrap();
        for (listener, bytes) in [(&mut left, left_limit), (&mut right, right_limit)] {
            if let Some(bytes) = bytes {
                listener.set_replicated_egress_bytes(bytes);
            }
        }
        thread::scope(|scope| {
            let timeout = Duration::from_secs(2);
            let left_members = members.clone();
            let dialer = scope.spawn(move || left.connect(0, left_members, timeout));
            let right = right.connect(1, members, timeout);
            for group in [dialer.join().unwrap(), right] {
                assert_eq!(
                    group.is_ok(),
                    left_limit == right_limit,
                    "egress options {left_limit:?} and {right_limit:?}: {:?}",
                    group.as_ref().err()
                );
                if let Ok(group) = group {
                    assert_eq!(group.replicated_egress_bytes, left_limit);
                }
            }
        });
    }
}

fn all_reduce_i32(comm: &Comm, value: i32, output: &mut i32) -> i32 {
    ncclAllReduce(
        (&value as *const i32).cast(),
        (output as *mut i32).cast(),
        1,
        DataType::Int32 as i32,
        ReduceOp::Sum as i32,
        std::ptr::from_ref(comm).cast_mut(),
        7 as *mut c_void,
    )
}

#[test]
fn rankless_replacement_preserves_device_identity_and_isolates_the_old_failure() {
    let [a, b, c, replacement] = [
        DeviceId::new(NodeId::from_bytes([1; 16]), 0),
        DeviceId::new(NodeId::from_bytes([2; 16]), 0),
        DeviceId::new(NodeId::from_bytes([2; 16]), 1),
        DeviceId::new(NodeId::from_bytes([3; 16]), 0),
    ];
    let group = GroupId(NodeId::derive("native group"));
    let old = GroupVersion { group, epoch: 1 };
    let new = GroupVersion { group, epoch: 2 };
    let independent = GroupVersion {
        group: GroupId(NodeId::derive("native independent group")),
        epoch: 1,
    };
    let mut original = rankless_comms(old, &[c, a, b], None);
    let running = rankless_comms(independent, &[c, b], None);
    assert_eq!(original[0].peer_slot(a), Some(0));
    assert_eq!(original[0].peer_slot(b), Some(1));
    assert_eq!(original[0].peer_slot(c), Some(2));
    drop(original.remove(1));

    thread::scope(|scope| {
        for comm in &original {
            scope.spawn(move || {
                let mut output = -1;
                assert_ne!(all_reduce_i32(comm, 1, &mut output), NCCL_SUCCESS);
                assert_eq!(output, -1);
                assert_eq!(comm.peers_failed(), Some(true));
            });
        }
        for comm in &running {
            scope.spawn(move || {
                let mut output = -1;
                assert_eq!(all_reduce_i32(comm, 4, &mut output), NCCL_SUCCESS);
                assert_eq!(output, 8);
                assert_eq!(comm.peers_failed(), Some(false));
            });
        }
    });

    let next = rankless_comms(new, &[replacement, c, b], None);
    thread::scope(|scope| {
        for comm in &next {
            scope.spawn(move || {
                assert_eq!(comm.peer_slot(a), None);
                assert_eq!(comm.peer_slot(b), Some(0));
                let mut output = -1;
                assert_eq!(all_reduce_i32(comm, 3, &mut output), NCCL_SUCCESS);
                assert_eq!(output, 9);
            });
        }
    });
    for comm in original {
        let mut output = -1;
        assert_ne!(all_reduce_i32(&comm, 1, &mut output), NCCL_SUCCESS);
        assert_eq!(output, -1);
    }
}

#[test]
fn peer_handshake_rejects_different_grants_with_identical_endpoints() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("native mismatched grants")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let (mut listeners, members) = rankless_listeners(version, &devices);
    let right = listeners.pop().unwrap();
    let left = listeners.pop().unwrap();
    let mut stale = members.clone();
    stale[1].grant.fence += 1;
    thread::scope(|scope| {
        let timeout = Duration::from_secs(2);
        let left = scope.spawn(move || left.connect(stale, None, timeout, timeout).is_err());
        assert!(right.connect(members, None, timeout, timeout).is_err());
        assert!(left.join().unwrap());
    });
}

#[test]
fn cancel_wakes_an_active_peer_call_and_rejects_reuse() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("native cancellation")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let mut peers = rankless_comms(version, &devices, None);
    let idle = peers.pop().unwrap();
    let waiting = peers.pop().unwrap();
    let mut status = -1;
    assert_eq!(
        ncclCommGetAsyncError(waiting.as_ptr(), &mut status),
        NCCL_SUCCESS
    );
    assert_eq!(status, NCCL_SUCCESS);
    let Transport::Peers(remote) = &idle.transport else {
        unreachable!()
    };
    thread::scope(|scope| {
        let call = scope.spawn(|| {
            let mut output = -1;
            let result = all_reduce_i32(&waiting, 1, &mut output);
            assert_ne!(result, NCCL_SUCCESS);
            assert_eq!(output, -1);
        });
        // Read the operation header before cancelling so the call is in flight.
        let mut stream = &remote.link(0).collective;
        stream.set_nonblocking(false).unwrap();
        let mut header = [0; 24];
        stream.read_exact(&mut header).unwrap();
        assert!(waiting.cancel_peers());
        assert_eq!(waiting.peers_failed(), Some(true));
        call.join().unwrap();
    });
    assert_eq!(
        ncclCommGetAsyncError(waiting.as_ptr(), &mut status),
        NCCL_SUCCESS
    );
    assert_eq!(status, NCCL_REMOTE_ERROR);
    let mut output = -1;
    assert_ne!(all_reduce_i32(&waiting, 1, &mut output), NCCL_SUCCESS);
    assert_eq!(output, -1);
}

#[test]
fn point_to_point_waits_for_queue_credit_without_failing_the_group() {
    let peers = groups(2);
    let group = &peers[0];
    let link = group.link(1);
    let (send, receive) = sync_channel(1);
    send.send(DirectMessage {
        kind: DirectKind::Tensor(DataType::Uint8),
        payload: DirectPayload::Host(requests::HostInput::Fresh(vec![1])),
        queued_at: None,
    })
    .unwrap();
    *link.direct_write.lock().unwrap() = Some(send);

    thread::scope(move |scope| {
        let waiting = scope.spawn(|| group.send(1, DataType::Uint8, vec![2]));
        let deadline = Instant::now() + Duration::from_secs(2);
        while !waiting.is_finished() && link.direct_write.try_lock().is_ok() {
            assert!(
                Instant::now() < deadline,
                "sender did not reach the full queue"
            );
            thread::yield_now();
        }
        assert!(group.live().is_ok());
        assert!(!waiting.is_finished());
        assert!(
            matches!(receive.recv().unwrap().payload, DirectPayload::Host(bytes) if bytes.as_slice() == [1])
        );
        waiting.join().unwrap().unwrap();
        assert!(
            matches!(receive.recv().unwrap().payload, DirectPayload::Host(bytes) if bytes.as_slice() == [2])
        );
        assert!(group.live().is_ok());
    });
}

#[test]
fn direct_writer_recycles_staged_input_after_delivery() {
    let bytes = 128 * 1024;
    let (mut listeners, members) = listeners(2);
    listeners[0].staging_ceiling = bytes;
    let peers = connect_test_groups(listeners, members, Duration::from_secs(5));
    let sender = &peers[0];
    let mut staged = sender.requests.take_host_input(bytes).unwrap();
    let allocation = staged.as_slice().as_ptr();
    staged.as_mut().fill(67);
    assert!(sender.requests.take_host_input(bytes).is_none());
    sender.send_host_input(1, DataType::Uint8, staged).unwrap();
    let received = peers[1].recv(0, DataType::Uint8, bytes).unwrap();
    assert!(received.iter().all(|&byte| byte == 67));

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut staged = loop {
        if let Some(buffer) = sender.requests.take_host_input(bytes) {
            break buffer;
        }
        assert!(Instant::now() < deadline, "direct writer kept the buffer");
        thread::yield_now();
    };
    assert_eq!(staged.as_slice().as_ptr(), allocation);
    assert!(staged.as_slice().iter().all(|&byte| byte == 67));
    staged.as_mut().fill(83);
    sender.send_host_input(1, DataType::Uint8, staged).unwrap();
    let received = peers[1].recv(0, DataType::Uint8, bytes).unwrap();
    assert!(received.iter().all(|&byte| byte == 83));
}

#[test]
fn grouped_point_to_point_does_not_publish_after_cancellation() {
    struct CancelOnUpload {
        group: Arc<PeerGroup>,
        trace: bool,
    }

    impl DeviceRuntime for CancelOnUpload {
        fn copy_host_to_device(&self, target: u64, source: &[u8]) -> Result<(), BackendError> {
            HostDevice.copy_host_to_device(target, source)?;
            if self.trace {
                println!(
                    "PLAIT_TLC_P2P_DELIVERY_TRACE [event |-> \"uploaded\", value |-> {}, failed |-> {}]",
                    source[0],
                    if self.group.is_failed() {
                        "TRUE"
                    } else {
                        "FALSE"
                    }
                );
            }
            self.group.cancel();
            if self.trace {
                println!(
                    "PLAIT_TLC_P2P_DELIVERY_TRACE [event |-> \"cancelled\", failed |-> {}]",
                    if self.group.is_failed() {
                        "TRUE"
                    } else {
                        "FALSE"
                    }
                );
            }
            Ok(())
        }

        fn copy_device_to_host(&self, source: u64, target: &mut [u8]) -> Result<(), BackendError> {
            HostDevice.copy_device_to_host(source, target)
        }
    }

    let group = groups(1).pop().unwrap();
    let trace = std::env::var_os("PLAIT_TLC_P2P_DELIVERY_TRACE").is_some();
    let runtime = Box::new(CancelOnUpload {
        group: group.clone(),
        trace,
    });
    let mut comm = Comm::with_peers(group, 0, 1, 0, runtime);
    let mut output = [0u8; 2];
    let input = [41u8, 42];
    let stream = 7 as *mut c_void;
    let dtype = DataType::Uint8 as i32;
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    for (value, target) in input.iter().zip(&mut output) {
        assert_eq!(
            ncclSend(
                std::ptr::from_ref(value).cast(),
                1,
                dtype,
                0,
                &mut comm,
                stream
            ),
            NCCL_SUCCESS
        );
        assert_eq!(
            ncclRecv(
                std::ptr::from_mut(target).cast(),
                1,
                dtype,
                0,
                &mut comm,
                stream
            ),
            NCCL_SUCCESS
        );
    }
    if trace {
        println!(
            "PLAIT_TLC_P2P_DELIVERY_TRACE [event |-> \"staged_calls\", first |-> {}, second |-> {}, firstBefore |-> {}, secondBefore |-> {}]",
            input[0], input[1], output[0], output[1]
        );
    }
    let result = ncclGroupEnd();
    if trace {
        println!(
            "PLAIT_TLC_P2P_DELIVERY_TRACE [event |-> \"group_end\", status |-> {result}, first |-> {}, second |-> {}]",
            output[0], output[1]
        );
    }
    assert_eq!(output, [41, 0]);
    assert_eq!(result, NCCL_INVALID_USAGE);
}

#[test]
fn grouped_point_to_point_transposes_self_and_remote_blocks() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("grouped host exchange")),
        epoch: 1,
    };
    let devices = [1, 2, 3].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let peers = rankless_comms(version, &devices, None);
    let input: [[i32; 3]; 3] =
        std::array::from_fn(|source| std::array::from_fn(|dest| (100 * source + dest) as i32));
    let mut output = [[-1i32; 3]; 3];
    let stream = 7 as *mut c_void;
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    for (slot, comm) in peers.iter().enumerate() {
        for peer in [slot, (slot + 2) % 3, (slot + 1) % 3] {
            assert_eq!(
                ncclSend(
                    (&input[slot][peer] as *const i32).cast(),
                    1,
                    DataType::Int32 as i32,
                    peer as i32,
                    comm.as_ptr(),
                    stream,
                ),
                NCCL_SUCCESS
            );
            assert_eq!(
                ncclRecv(
                    (&mut output[slot][peer] as *mut i32).cast(),
                    1,
                    DataType::Int32 as i32,
                    peer as i32,
                    comm.as_ptr(),
                    stream,
                ),
                NCCL_SUCCESS
            );
        }
    }
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    assert_eq!(output, [[-1; 3]; 3]);
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    let transpose = std::array::from_fn(|dest| std::array::from_fn(|source| input[source][dest]));
    assert_eq!(output, transpose);

    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    let mut collective_output = [[-1i32; 3]; 3];
    for (slot, comm) in peers.iter().enumerate() {
        assert_eq!(
            ncclAlltoAll(
                input[slot].as_ptr().cast(),
                collective_output[slot].as_mut_ptr().cast(),
                1,
                DataType::Int32 as i32,
                comm.as_ptr(),
                stream,
            ),
            NCCL_SUCCESS
        );
    }
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    assert_eq!(collective_output, transpose);

    let mut in_place = input;
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    for (buffer, comm) in in_place.iter_mut().zip(&peers) {
        let ptr = buffer.as_mut_ptr().cast();
        assert_eq!(
            ncclAlltoAll(ptr, ptr, 1, DataType::Int32 as i32, comm.as_ptr(), stream),
            NCCL_SUCCESS
        );
    }
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    assert_eq!(in_place, transpose);

    let comm = peers[0].as_ptr();
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    assert_eq!(
        ncclSend(
            input[0].as_ptr().cast(),
            1,
            DataType::Int32 as i32,
            0,
            comm,
            stream
        ),
        NCCL_SUCCESS
    );
    assert_eq!(
        ncclAllReduce(
            input[0].as_ptr().cast(),
            output[0].as_mut_ptr().cast(),
            1,
            DataType::Int32 as i32,
            ReduceOp::Sum as i32,
            comm,
            stream,
        ),
        NCCL_INVALID_USAGE
    );
    assert_eq!(ncclGroupEnd(), NCCL_INVALID_USAGE);
    assert_eq!(output, transpose);
}

#[test]
fn grouped_reductions_keep_custom_operators_alive_until_execution() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("grouped reduction operator")),
        epoch: 1,
    };
    let devices = [1, 2, 3].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let peers = rankless_comms(version, &devices, None);
    let input = [2.0f32, 3.0, 4.0];
    let scales = [4.0f32, 5.0, 6.0];
    let mut scaled = [-1.0f32; 3];
    let mut plain = [-1.0f32; 3];
    let stream = 7 as *mut c_void;
    let datatype = DataType::Float32 as i32;
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    for (slot, comm) in peers.iter().enumerate() {
        let comm = comm.as_ptr();
        let mut operator = -1;
        assert_eq!(
            ncclRedOpCreatePreMulSum(
                &mut operator,
                std::ptr::from_ref(&scales[slot]).cast(),
                datatype,
                1,
                comm,
            ),
            NCCL_SUCCESS
        );
        let send = std::ptr::from_ref(&input[slot]).cast();
        assert_eq!(
            ncclAllReduce(
                send,
                std::ptr::from_mut(&mut scaled[slot]).cast(),
                1,
                datatype,
                operator,
                comm,
                stream,
            ),
            NCCL_SUCCESS
        );
        assert_eq!(ncclRedOpDestroy(operator, comm), NCCL_SUCCESS);
        assert_eq!(
            ncclAllReduce(
                send,
                std::ptr::from_mut(&mut plain[slot]).cast(),
                1,
                datatype,
                ReduceOp::Sum as i32,
                comm,
                stream,
            ),
            NCCL_SUCCESS
        );
    }
    assert_eq!(scaled, [-1.0; 3]);
    assert_eq!(plain, [-1.0; 3]);
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    assert_eq!(scaled, [47.0; 3]);
    assert_eq!(plain, [9.0; 3]);
}

#[test]
fn nested_point_to_point_rounds_publish_before_dependent_sends() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("nested exchange rounds")),
        epoch: 1,
    };
    let devices = [1, 2, 3, 4].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let peers = rankless_comms(version, &devices, None);
    let mut values = [[-1i32; 4]; 4];
    let stream = 7 as *mut c_void;
    assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
    for (rank, comm) in peers.iter().enumerate() {
        values[rank][rank] = 10 + rank as i32;
        let buffer = values[rank].as_mut_ptr();
        for count in [1, 2] {
            let start = rank & !(count - 1);
            let dest = (rank ^ count) as i32;
            assert_eq!(ncclGroupStart(), NCCL_SUCCESS);
            assert_eq!(
                ncclSend(
                    buffer.wrapping_add(start).cast(),
                    count,
                    DataType::Int32 as i32,
                    dest,
                    comm.as_ptr(),
                    stream,
                ),
                NCCL_SUCCESS
            );
            assert_eq!(
                ncclRecv(
                    buffer.wrapping_add(start ^ count).cast(),
                    count,
                    DataType::Int32 as i32,
                    dest,
                    comm.as_ptr(),
                    stream,
                ),
                NCCL_SUCCESS
            );
            assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
        }
    }
    assert_eq!(ncclGroupEnd(), NCCL_SUCCESS);
    assert_eq!(values, [[10, 11, 12, 13]; 4]);
}

fn submit_i32(kind: i32, count: usize, send: &[i32], comm: &RanklessComm) -> *mut PlaitPeerRequest {
    try_submit_i32(kind, count, send, comm).unwrap()
}

fn try_submit_i32(
    kind: i32,
    count: usize,
    send: &[i32],
    comm: &RanklessComm,
) -> Result<*mut PlaitPeerRequest, i32> {
    let desc = PlaitPeerCollective {
        kind,
        datatype: DataType::Int32 as i32,
        reduction: ReduceOp::Sum as i32,
        root: 1,
        count,
    };
    let send = if send.is_empty() {
        std::ptr::null()
    } else {
        send.as_ptr().cast()
    };
    let mut request = std::ptr::null_mut();
    let status = unsafe {
        plaitPeerCollectiveSubmit(comm.as_ptr(), &desc, send, 7 as *mut c_void, &mut request)
    };
    if status != NCCL_SUCCESS {
        assert!(request.is_null());
        return Err(status);
    }
    Ok(request)
}

fn wait_i32(comm: &RanklessComm, request: &mut *mut PlaitPeerRequest, output: &mut [i32]) -> i32 {
    unsafe {
        plaitPeerRequestWait(
            comm.as_ptr(),
            request,
            output.as_mut_ptr().cast(),
            std::mem::size_of_val(output),
            7 as *mut c_void,
        )
    }
}

#[test]
fn unavailable_device_request_leaves_the_collective_sequence_available() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("unavailable device request")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let peers = rankless_comms(version, &devices, None);
    let descriptor = PlaitPeerCollective {
        kind: 1,
        datatype: DataType::Float32 as i32,
        reduction: ReduceOp::Sum as i32,
        root: 0,
        count: 1,
    };
    let source = 1.0f32;
    for comm in &peers {
        let mut request = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::native::plaitPeerDeviceCollectiveSubmit(
                    comm.as_ptr(),
                    &descriptor,
                    std::ptr::from_ref(&source).cast(),
                    std::ptr::null_mut(),
                    &mut request,
                )
            },
            crate::native::PLAIT_PEER_UNSUPPORTED,
        );
        assert!(request.is_null());
    }
    let mut accepted: Vec<_> = peers
        .iter()
        .map(|comm| submit_i32(1, 1, &[1], comm))
        .collect();
    for (comm, request) in peers.iter().zip(&mut accepted) {
        let mut result = [0];
        let original = *request;
        assert_eq!(
            unsafe {
                plaitPeerRequestEnqueue(
                    comm.as_ptr(),
                    request,
                    result.as_mut_ptr().cast(),
                    std::mem::size_of_val(&result),
                    std::ptr::null_mut(),
                )
            },
            crate::native::PLAIT_PEER_UNSUPPORTED,
        );
        assert_eq!(*request, original);
        assert_eq!(wait_i32(comm, request, &mut result), NCCL_SUCCESS);
        assert_eq!(result, [2]);
    }
}

#[test]
fn asynchronous_staging_budget_covers_buffered_and_abandoned_results() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("asynchronous peer staging budget")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let mut peers = rankless_comms(version, &devices, None);
    let [left, right] = peers.as_mut_slice() else {
        unreachable!()
    };
    let Transport::Peers(group) = &mut left.0.transport else {
        unreachable!()
    };
    // One i32 reduction requires four bytes of input and four of output.
    Arc::get_mut(group).unwrap().requests = requests::Dispatcher::new(8);
    let Transport::Peers(group) = &left.transport else {
        unreachable!()
    };
    for _ in 0..=requests::QUEUE_DEPTH {
        assert_eq!(try_submit_i32(2, 1, &[1], left), Err(PLAIT_PEER_BUSY));
    }
    assert_eq!(group.order.lock().unwrap().submitted, 0);

    let mut buffered = submit_i32(1, 1, &[1], left);
    let mut output = [-1];
    assert_eq!(all_reduce_i32(right, 4, &mut output[0]), NCCL_SUCCESS);
    assert_eq!(output, [5]);
    let mut ready = 0;
    let deadline = Instant::now() + Duration::from_secs(2);
    while ready == 0 {
        assert_eq!(
            unsafe { plaitPeerRequestTest(buffered, &mut ready) },
            NCCL_SUCCESS
        );
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(try_submit_i32(1, 1, &[2], left), Err(PLAIT_PEER_BUSY));
    assert_eq!(group.order.lock().unwrap().submitted, 1);

    // A worker under local pressure may run the very same operation through
    // the blocking path while its peer accepts an asynchronous request.
    let mut remote = submit_i32(1, 1, &[10], right);
    assert_eq!(all_reduce_i32(left, 2, &mut output[0]), NCCL_SUCCESS);
    assert_eq!(output, [12]);
    assert_eq!(wait_i32(right, &mut remote, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [12]);
    assert_eq!(wait_i32(left, &mut buffered, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [5]);

    let abandoned = submit_i32(1, 1, &[7], left);
    assert_eq!(unsafe { plaitPeerRequestDestroy(abandoned) }, NCCL_SUCCESS);
    assert_eq!(try_submit_i32(1, 1, &[6], left), Err(PLAIT_PEER_BUSY));
    assert_eq!(all_reduce_i32(right, 1, &mut output[0]), NCCL_SUCCESS);
    assert_eq!(output, [8]);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match try_submit_i32(1, 1, &[6], left) {
            Ok(mut reused) => {
                assert_eq!(all_reduce_i32(right, 3, &mut output[0]), NCCL_SUCCESS);
                assert_eq!(wait_i32(left, &mut reused, &mut output), NCCL_SUCCESS);
                assert_eq!(output, [9]);
                break;
            }
            Err(PLAIT_PEER_BUSY) => {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            Err(error) => panic!("staging retry failed: {error}"),
        }
    }
}

#[test]
fn asynchronous_collectives_stage_inputs_and_share_blocking_order() {
    let version = GroupVersion {
        group: GroupId(NodeId::derive("ordered asynchronous peer requests")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let peers = rankless_comms(version, &devices, None);
    let [left, right] = peers.as_slice() else {
        unreachable!()
    };
    let mut input = vec![7];
    let mut first = submit_i32(1, 1, &input, left);
    input[0] = 89;
    drop(input);
    let mut ready = 1;
    assert_eq!(
        unsafe { plaitPeerRequestTest(first, &mut ready) },
        NCCL_SUCCESS
    );
    assert_eq!(ready, 0);
    let mut output = [-1];
    assert_eq!(
        wait_i32(right, &mut first, &mut output),
        PLAIT_PEER_INVALID_ARGUMENT
    );
    assert!(!first.is_null());

    thread::scope(|scope| {
        let blocking = scope.spawn(|| {
            let mut received = -1;
            assert_eq!(all_reduce_i32(left, 11, &mut received), NCCL_SUCCESS);
            assert_eq!(received, 24);
        });
        let mut received = -1;
        assert_eq!(all_reduce_i32(right, 5, &mut received), NCCL_SUCCESS);
        assert_eq!(received, 12);
        assert_eq!(all_reduce_i32(right, 13, &mut received), NCCL_SUCCESS);
        assert_eq!(received, 24);
        blocking.join().unwrap();
    });
    assert_eq!(wait_i32(left, &mut first, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [12]);
    assert!(first.is_null());

    let abandoned = submit_i32(4, 1, &[], left);
    unsafe { plaitPeerRequestDestroy(abandoned) };
    let mut root = submit_i32(4, 1, &[3], right);
    assert_eq!(wait_i32(right, &mut root, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [3]);

    let mut first = submit_i32(3, 1, &[2, 3], left);
    let mut second = submit_i32(3, 1, &[5, 7], right);
    assert_eq!(wait_i32(left, &mut first, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [7]);
    assert_eq!(wait_i32(right, &mut second, &mut output), NCCL_SUCCESS);
    assert_eq!(output, [10]);

    let mut first = submit_i32(2, 1, &[1], left);
    let mut second = submit_i32(2, 1, &[2], right);
    let mut output = [-1, -1];
    for (comm, request) in [(left, &mut first), (right, &mut second)] {
        assert_eq!(wait_i32(comm, request, &mut output), NCCL_SUCCESS);
        assert_eq!(output, [1, 2]);
    }

    let mut first = submit_i32(5, 1, &[5], left);
    let mut second = submit_i32(5, 1, &[6], right);
    assert_eq!(wait_i32(left, &mut first, &mut []), NCCL_SUCCESS);
    assert_eq!(wait_i32(right, &mut second, &mut output[..1]), NCCL_SUCCESS);
    assert_eq!(output[0], 11);

    let mut pending = submit_i32(1, 1, &[1], left);
    let mut remote = submit_i32(1, 1, &[2], right);
    assert_eq!(wait_i32(right, &mut remote, &mut output[..1]), NCCL_SUCCESS);
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        assert_eq!(
            unsafe { plaitPeerRequestTest(pending, &mut ready) },
            NCCL_SUCCESS
        );
        if ready != 0 {
            break;
        }
        assert!(Instant::now() < deadline, "left result did not complete");
        thread::yield_now();
    }
    left.cancel_peers();
    output[0] = -1;
    assert_ne!(wait_i32(left, &mut pending, &mut output[..1]), NCCL_SUCCESS);
    assert_eq!(output[0], -1);
}

#[test]
fn cancellation_drains_pending_requests_without_writing_output() {
    struct TracedDevice(Arc<AtomicUsize>);

    impl DeviceRuntime for TracedDevice {
        fn copy_host_to_device(&self, target: u64, source: &[u8]) -> Result<(), BackendError> {
            HostDevice.copy_host_to_device(target, source)
        }

        fn copy_device_to_host(&self, source: u64, target: &mut [u8]) -> Result<(), BackendError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            HostDevice.copy_device_to_host(source, target)
        }

        fn synchronize_stream(&self, stream: u64) -> Result<(), BackendError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            HostDevice.synchronize_stream(stream)
        }
    }

    let version = GroupVersion {
        group: GroupId(NodeId::derive("native asynchronous cancellation")),
        epoch: 1,
    };
    let devices = [1, 2].map(|index| DeviceId::new(NodeId::from_bytes([index; 16]), 0));
    let mut peers = rankless_comms(version, &devices, None);
    let [waiting, idle] = peers.as_mut_slice() else {
        unreachable!()
    };
    let device_calls = Arc::new(AtomicUsize::new(0));
    waiting.0.runtime = Box::new(TracedDevice(Arc::clone(&device_calls)));
    let mut first = submit_i32(1, 1, &[1], waiting);
    let mut queued = submit_i32(1, 1, &[2], waiting);
    let Transport::Peers(remote) = &idle.transport else {
        unreachable!()
    };
    let mut header = [0; 24];
    let mut stream = &remote.link(0).collective;
    stream.set_nonblocking(false).unwrap();
    stream.read_exact(&mut header).unwrap();
    let Transport::Peers(group) = &waiting.transport else {
        unreachable!()
    };
    let op = Collective::AllReduce(DataType::Int32, ReduceOp::Sum);
    let submit = || {
        let admission = group.requests.admit(8).ok_or(io::ErrorKind::WouldBlock)?;
        requests::Dispatcher::submit(
            group,
            op,
            requests::Input::Host(requests::HostInput::Fresh(vec![0; 4])),
            admission,
        )
    };
    let remaining = (0..requests::QUEUE_DEPTH - 1)
        .map(|_| submit().unwrap())
        .collect::<Vec<_>>();
    let submitted = group.order.lock().unwrap().submitted;
    let Err(error) = submit() else {
        panic!("the pending collective queue exceeded capacity");
    };
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(device_calls.load(Ordering::Relaxed), 4);
    assert_eq!(try_submit_i32(1, 1, &[3], waiting), Err(PLAIT_PEER_BUSY));
    assert_eq!(device_calls.load(Ordering::Relaxed), 4);
    assert_eq!(group.order.lock().unwrap().submitted, submitted);
    assert!(waiting.cancel_peers());
    let mut output = [-1];
    for request in [&mut first, &mut queued] {
        assert_ne!(wait_i32(waiting, request, &mut output), NCCL_SUCCESS);
        assert!(request.is_null());
        assert_eq!(output, [-1]);
    }
    for completion in remaining {
        assert!(completion.wait().is_err());
    }
}
