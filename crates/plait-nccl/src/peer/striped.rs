//! Parallel TCP transfers under one peer collective sequence.

use std::io;
use std::net::TcpStream;
use std::sync::OnceLock;
use std::thread;

use plait_core::group::GroupFault;

use super::{Collective, PeerGroup, fold_half_pair, frame, shard_ranges};
use crate::profile::Timer;

pub(super) const MIN_STRIPED_BYTES: usize = 8 * 1024 * 1024;
const MAX_CACHED_INPUT_BYTES: usize = 64 * 1024 * 1024;
const STRIPED_SCATTER: u8 = 3;
const STRIPED_GATHER: u8 = 4;

impl PeerGroup {
    pub(super) fn striped_sum(
        &self,
        operation: Collective,
        sequence: u64,
        input: &[u8],
        wire: &mut Timer,
        fold: &mut Timer,
    ) -> io::Result<Vec<u8>> {
        let link = self.link(1 - self.slot);
        let (_, dtype, _, _) = operation.wire();
        let ranges = shard_ranges(input.len(), dtype.bytes(), link.stripes.len() + 1);
        let mut output = vec![0; input.len()];
        let mut remaining = output.as_mut_slice();
        let trace = frame::ShardTrace::new(self, sequence);
        let reuse_scratch = link.reuse_stripe_scratch && input.len() <= MAX_CACHED_INPUT_BYTES;
        let failure = OnceLock::new();
        let fail = |error| {
            if failure.set(error).is_ok() {
                self.fail(GroupFault::Transport);
            }
        };
        thread::scope(|scope| {
            let mut jobs = Vec::with_capacity(ranges.len());
            for (stripe, (stream, range)) in std::iter::once(&link.collective)
                .chain(&link.stripes)
                .zip(ranges)
                .enumerate()
            {
                let source = &input[range];
                let (target, rest) = std::mem::take(&mut remaining).split_at_mut(source.len());
                remaining = rest;
                let (mut transfer_time, mut fold_time) = (wire.fresh(), fold.fresh());
                let trace = trace.map(|trace| trace.for_stripe(stripe));
                let cancel = &fail;
                let task = thread::Builder::new()
                    .name("plait-tcp-stripe".into())
                    .spawn_scoped(scope, move || {
                        if let Err(error) = self.reduce_stripe(
                            operation,
                            sequence,
                            stream,
                            source,
                            target,
                            reuse_scratch,
                            &mut transfer_time,
                            &mut fold_time,
                            trace.as_ref(),
                        ) {
                            cancel(error);
                        }
                        (transfer_time, fold_time)
                    });
                match task {
                    Ok(job) => jobs.push(job),
                    Err(error) => {
                        fail(error);
                        break;
                    }
                }
            }
            for job in jobs {
                match job.join() {
                    Ok((transfer_time, fold_time)) => {
                        wire.merge_max(transfer_time);
                        fold.merge_max(fold_time);
                    }
                    Err(_) => fail(io::Error::other("peer TCP stripe worker panicked")),
                }
            }
        });
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }
        // The user buffer cannot see a prefix that survived a stripe failure.
        self.live()?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_stripe(
        &self,
        operation: Collective,
        sequence: u64,
        stream: &TcpStream,
        input: &[u8],
        output: &mut [u8],
        reuse_scratch: bool,
        wire: &mut Timer,
        fold: &mut Timer,
        trace: Option<&frame::ShardTrace>,
    ) -> io::Result<()> {
        let (_, dtype, _, _) = operation.wire();
        let peer = 1 - self.slot;
        let ranges = shard_ranges(input.len(), dtype.bytes(), 2);
        let local = &input[ranges[self.slot].clone()];
        let mut pooled = if reuse_scratch {
            self.requests.take_scratch(local.len())
        } else {
            None
        };
        let mut temporary;
        let received = match &mut pooled {
            Some(buffer) => &mut buffer.bytes[..local.len()],
            None => {
                temporary = vec![0; local.len()];
                &mut temporary
            }
        };
        let (first, second) = output.split_at_mut(ranges[0].len());
        let (gather_send, gather_recv) = if self.slot == 0 {
            (first, second)
        } else {
            (second, first)
        };
        let lane = frame::ScatterGatherLane::new(
            peer,
            stream,
            &input[ranges[peer].clone()],
            received,
            gather_recv,
        );
        let result = frame::ScatterGather {
            scatter_header: operation.header(sequence, input.len(), STRIPED_SCATTER),
            gather_header: operation.header(sequence, input.len(), STRIPED_GATHER),
            gather_send,
        }
        .run(
            &mut [lane],
            self.timeout,
            wire,
            trace,
            |start, lanes, output| {
                let range = start..start + output.len();
                fold.measure(|| {
                    fold_half_pair(
                        self.slot,
                        dtype,
                        &local[range.clone()],
                        &lanes[0].contribution()[range],
                        output,
                    );
                });
            },
        );
        if result.is_ok()
            && let Some(buffer) = pooled
        {
            self.requests.recycle_scratch(buffer, || !self.is_failed());
        }
        result
    }
}
