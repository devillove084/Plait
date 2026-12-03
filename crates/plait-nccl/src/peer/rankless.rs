//! Bind the peer sockets and temporary slots to a committed device assignment.

use std::collections::BTreeMap;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use plait_core::DeviceId;
pub use plait_core::group::GroupMember as RanklessMember;
use plait_core::group::{GroupManifest, WorkerGrant};
use sha2::{Digest, Sha256};

#[cfg(feature = "control")]
use super::{Bootstrap, requests};
use super::{GrantBinding, Listener, PeerGroup};

pub struct RanklessListener {
    listener: Listener,
    grant: WorkerGrant,
}

/// Context axes within a DP replica ordered by PP, PCP, then TP.
#[cfg(feature = "control")]
#[derive(Clone, Copy)]
pub struct ContextParallelLayout {
    pub tensor: usize,
    pub prefill: usize,
    pub decode: usize,
}

#[cfg(feature = "control")]
impl ContextParallelLayout {
    pub(crate) fn valid(self, width: usize) -> bool {
        let Some(stage) = self.tensor.checked_mul(self.prefill) else {
            return false;
        };
        if stage == 0 || width == 0 || width % stage != 0 || self.decode == 0 {
            return false;
        }
        if self.prefill == 1 {
            self.tensor % self.decode == 0
        } else {
            [1, self.prefill, stage].contains(&self.decode)
        }
    }

    fn members(self, width: usize, slot: usize) -> [Vec<usize>; 4] {
        let stage_width = self.tensor * self.prefill;
        let local = slot % stage_width;
        let stage_start = slot - local;
        let tensor_slot = local % self.tensor;
        let prefill_slot = local / self.tensor;
        let row_start = slot - tensor_slot;
        let decode_position = tensor_slot * self.prefill + prefill_slot;
        let decode_start = decode_position - decode_position % self.decode;
        [
            (row_start..row_start + self.tensor).collect(),
            (local..width).step_by(stage_width).collect(),
            (decode_start..decode_start + self.decode)
                .map(|index| {
                    stage_start + (index % self.prefill) * self.tensor + index / self.prefill
                })
                .collect(),
            (stage_start + tensor_slot..stage_start + stage_width)
                .step_by(self.tensor)
                .collect(),
        ]
    }
}

/// MoE layout ordered by DP, PP, PCP, then TP.
#[cfg(feature = "control")]
#[derive(Clone, Copy)]
pub struct ExpertParallelLayout {
    pub context: ContextParallelLayout,
    pub data: usize,
}

#[cfg(feature = "control")]
#[derive(Clone, Copy)]
pub(crate) enum ModelScopes {
    Context(ContextParallelLayout),
    Expert(ExpertParallelLayout),
}

#[cfg(feature = "control")]
impl ModelScopes {
    pub(crate) fn count(self) -> usize {
        match self {
            Self::Context(context) => {
                if context.prefill > 1 {
                    4
                } else {
                    3
                }
            }
            Self::Expert(_) => 6,
        }
    }

    pub(crate) fn valid(self, width: usize) -> bool {
        match self {
            Self::Context(context) => {
                (context.prefill > 1 || context.decode > 1) && context.valid(width)
            }
            Self::Expert(expert) => {
                width.checked_rem(expert.data) == Some(0)
                    && expert.context.valid(width / expert.data)
            }
        }
    }

    fn members(self, width: usize, slot: usize) -> [Vec<usize>; 6] {
        match self {
            Self::Context(context) => {
                let [tp, pp, dcp, pcp] = context.members(width, slot);
                [tp, pp, dcp, pcp, Vec::new(), Vec::new()]
            }
            Self::Expert(expert) => {
                let replica_width = width / expert.data;
                let local = slot % replica_width;
                let replica_start = slot - local;
                let [tp, pp, dcp, pcp] =
                    expert
                        .context
                        .members(replica_width, local)
                        .map(|mut members| {
                            for member in &mut members {
                                *member += replica_start;
                            }
                            members
                        });
                let stage_width = expert.context.tensor * expert.context.prefill;
                let stage_start = local - local % stage_width;
                let dp = (local..width).step_by(replica_width).collect();
                let ep = (stage_start..width)
                    .step_by(replica_width)
                    .flat_map(|start| start..start + stage_width)
                    .collect();
                [tp, pp, dcp, pcp, dp, ep]
            }
        }
    }

    fn wire_digest(self, binding: &GrantBinding) -> [u8; 32] {
        let mut digest = Sha256::new();
        let context = match self {
            Self::Context(context) => {
                if context.prefill > 1 {
                    digest.update(b"plait-peer-context-v1");
                    digest.update((context.prefill as u64).to_le_bytes());
                } else {
                    digest.update(b"plait-peer-decode-context-v1");
                }
                context
            }
            Self::Expert(expert) => {
                digest.update(b"plait-peer-expert-v1");
                digest.update((expert.data as u64).to_le_bytes());
                digest.update((expert.context.prefill as u64).to_le_bytes());
                expert.context
            }
        };
        digest.update(binding.handshake_digest);
        digest.update((context.tensor as u64).to_le_bytes());
        digest.update((context.decode as u64).to_le_bytes());
        digest.finalize().into()
    }
}

impl RanklessListener {
    pub fn bind(address: SocketAddr, ticket: [u8; 16], grant: WorkerGrant) -> io::Result<Self> {
        let listener = Listener::bind_in_epoch(address, ticket, grant.version)?;
        Ok(Self { listener, grant })
    }

    pub fn member(&self) -> RanklessMember {
        RanklessMember {
            grant: self.grant,
            endpoint: self.listener.endpoint(),
        }
    }

    /// Set the per-worker replicated AllReduce payload cap before connecting.
    pub(crate) fn set_replicated_egress_bytes(&mut self, bytes: u64) {
        self.listener.set_replicated_egress_bytes(bytes);
    }

    pub(crate) fn set_local_runtime(&mut self, device: usize, runtime: &dyn crate::DeviceRuntime) {
        self.listener.set_local_runtime(device, runtime);
    }

    #[cfg(feature = "control")]
    pub(crate) fn with_staging_ceiling(mut self, bytes: u64) -> Self {
        self.listener.staging_ceiling = usize::try_from(bytes).unwrap_or(usize::MAX);
        self
    }

    pub(crate) fn connect(
        self,
        members: Vec<RanklessMember>,
        layout: Option<&[DeviceId]>,
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> io::Result<Arc<PeerGroup>> {
        let (slot, endpoints, binding) = self.resolve(members, layout)?;
        self.listener
            .connect_bound(slot, endpoints, Some(binding), timeout, bootstrap_timeout)
    }

    #[cfg(feature = "control")]
    pub(crate) fn connect_axes(
        self,
        members: Vec<RanklessMember>,
        layout: &[DeviceId],
        tensor_parallel: usize,
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> io::Result<(Arc<PeerGroup>, Arc<PeerGroup>)> {
        let (slot, endpoints, binding) = self.resolve(members, Some(layout))?;
        let world = endpoints.len();
        if tensor_parallel <= 1 || tensor_parallel >= world || world % tensor_parallel != 0 {
            return Err(invalid("mixed layout requires nontrivial TP and PP sizes"));
        }
        let tensor_slot = slot % tensor_parallel;
        let pipeline_slot = slot / tensor_parallel;
        let row_start = pipeline_slot * tensor_parallel;
        let tensor_members = (row_start..row_start + tensor_parallel).collect::<Vec<_>>();
        let pipeline_members = (tensor_slot..world)
            .step_by(tensor_parallel)
            .collect::<Vec<_>>();
        let mut expected = vec![false; world];
        for &member in tensor_members.iter().chain(&pipeline_members) {
            expected[member] = true;
        }

        // Each pair shares at most one axis. Bootstrap those links once against
        // the full version and reject peers that derived a different topology.
        let mut digest = Sha256::new();
        digest.update(b"plait-peer-model-parallel-v1");
        digest.update(binding.handshake_digest);
        digest.update((tensor_parallel as u64).to_le_bytes());
        let manifest = self.listener.wire_digest(digest.finalize().into());
        let requests = requests::Dispatcher::from_env(self.listener.staging_ceiling)?;
        let mut links = self.listener.connect_links(
            &endpoints,
            &expected,
            Bootstrap::new(slot, manifest, timeout, bootstrap_timeout)?,
        )?;
        let mut axis = |members: Vec<usize>, slot, name: &[u8], requests, egress| {
            let mut digest = Sha256::new();
            digest.update(manifest);
            digest.update(name);
            digest.update((members[0] as u64).to_le_bytes());
            let profile = digest.finalize().into();
            let devices = members
                .iter()
                .map(|&index| binding.devices[index])
                .collect();
            let use_local = self
                .listener
                .local_scope(members.iter().map(|&index| endpoints[index].address));
            let links = members
                .into_iter()
                .map(|index| links[index].take())
                .collect();
            PeerGroup::new(
                slot,
                links,
                profile,
                timeout,
                egress,
                requests,
                Some(GrantBinding {
                    devices,
                    digest: binding.digest,
                    handshake_digest: manifest,
                    #[cfg(feature = "python")]
                    local_grant: self.grant,
                }),
                use_local,
            )
        };
        let tensor = axis(
            tensor_members,
            tensor_slot,
            b"tp",
            requests.share_staging(),
            self.listener.replicated_egress_bytes,
        )?;
        let pipeline = axis(pipeline_members, pipeline_slot, b"pp", requests, None)?;
        Ok((tensor, pipeline))
    }

    #[cfg(feature = "control")]
    pub(crate) fn connect_model_scopes<const SCOPES: usize>(
        self,
        members: Vec<RanklessMember>,
        layout: &[DeviceId],
        scopes: ModelScopes,
        timeout: Duration,
        bootstrap_timeout: Duration,
    ) -> io::Result<[Arc<PeerGroup>; SCOPES]> {
        let (slot, endpoints, binding) = self.resolve(members, Some(layout))?;
        let width = endpoints.len();
        if !scopes.valid(width) || SCOPES != scopes.count() {
            return Err(invalid("invalid committed model scope geometry"));
        }
        let axes = scopes.members(width, slot);
        let mut expected = vec![[false; SCOPES]; width];
        for (axis, members) in axes.iter().take(SCOPES).enumerate() {
            for &member in members {
                expected[member][axis] = true;
            }
        }

        // Overlapping scopes use separate streams bound to the same grant.
        let manifest = self.listener.wire_digest(scopes.wire_digest(&binding));
        let requests = requests::Dispatcher::from_env(self.listener.staging_ceiling)?;
        let mut links = self.listener.connect_link_sets(
            &endpoints,
            &expected,
            Bootstrap::new(slot, manifest, timeout, bootstrap_timeout)?,
        )?;
        let groups: Vec<_> = (0..SCOPES)
            .map(|axis| {
                let members = &axes[axis];
                let local_slot = members
                    .iter()
                    .position(|&member| member == slot)
                    .expect("each context scope includes its local device");
                let mut digest = Sha256::new();
                digest.update(manifest);
                digest.update([axis as u8]);
                digest.update((members[0] as u64).to_le_bytes());
                let devices = members
                    .iter()
                    .map(|&member| binding.devices[member])
                    .collect();
                let links = members
                    .iter()
                    .map(|&member| links[member][axis].take())
                    .collect();
                PeerGroup::new(
                    local_slot,
                    links,
                    digest.finalize().into(),
                    timeout,
                    if axis == 0 {
                        self.listener.replicated_egress_bytes
                    } else {
                        None
                    },
                    requests.share_staging(),
                    Some(GrantBinding {
                        devices,
                        digest: binding.digest,
                        handshake_digest: manifest,
                        #[cfg(feature = "python")]
                        local_grant: self.grant,
                    }),
                    self.listener
                        .local_scope(members.iter().map(|&index| endpoints[index].address)),
                )
            })
            .collect::<io::Result<_>>()?;
        groups
            .try_into()
            .map_err(|_| invalid("wrong number of model scopes"))
    }

    fn resolve(
        &self,
        members: Vec<RanklessMember>,
        layout: Option<&[DeviceId]>,
    ) -> io::Result<(usize, Vec<super::Endpoint>, GrantBinding)> {
        let manifest = GroupManifest::new(self.grant.version, members)
            .ok_or_else(|| invalid("invalid peer group manifest"))?;
        let digest = manifest.digest();
        let (members, has_custom_order) = match layout {
            Some(devices)
                if !devices
                    .iter()
                    .copied()
                    .eq(manifest.members.iter().map(|member| member.grant.device)) =>
            {
                (order_members(manifest.members, devices)?, true)
            }
            _ => (manifest.members, false),
        };
        let local = self.member();
        let slot = members
            .iter()
            .position(|member| *member == local)
            .ok_or_else(|| {
                invalid("the local device grant and endpoint must match the peer manifest")
            })?;
        let devices: Vec<_> = members.iter().map(|member| member.grant.device).collect();
        let handshake_digest = if has_custom_order {
            let mut binding = Sha256::new();
            binding.update(b"plait-peer-slot-layout-v1");
            binding.update(digest);
            for device in &devices {
                binding.update(device.node.as_bytes());
                binding.update(device.ordinal.to_le_bytes());
            }
            binding.finalize().into()
        } else {
            digest
        };
        let binding = GrantBinding {
            devices,
            digest,
            handshake_digest,
            #[cfg(feature = "python")]
            local_grant: self.grant,
        };
        let endpoints = members.into_iter().map(|member| member.endpoint).collect();
        Ok((slot, endpoints, binding))
    }
}

fn order_members(
    members: Vec<RanklessMember>,
    layout: &[DeviceId],
) -> io::Result<Vec<RanklessMember>> {
    if layout.len() != members.len() {
        return Err(invalid(
            "slot layout must include each manifest device once",
        ));
    }
    let mut members: BTreeMap<_, _> = members
        .into_iter()
        .map(|member| (member.grant.device, member))
        .collect();
    layout
        .iter()
        .map(|device| {
            members
                .remove(device)
                .ok_or_else(|| invalid("slot layout must include each manifest device once"))
        })
        .collect()
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(all(test, feature = "control"))]
mod tests {
    use super::*;
    use crate::peer::Collective;
    use crate::{DataType, ReduceOp};
    use plait_core::NodeId;
    use plait_core::group::{GroupId, GroupVersion};

    #[test]
    fn decode_context_uses_independent_lanes_within_each_tensor_row() {
        let version = GroupVersion {
            group: GroupId(NodeId::from_bytes([7; 16])),
            epoch: 2,
        };
        let layout = (0..8)
            .map(|slot| DeviceId::new(NodeId::from_bytes([slot; 16]), 0))
            .collect::<Vec<_>>();
        let listeners = layout
            .iter()
            .enumerate()
            .map(|(slot, &device)| {
                RanklessListener::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    [slot as u8; 16],
                    WorkerGrant {
                        version,
                        device,
                        incarnation: 1,
                        fence: 1,
                    },
                )
                .unwrap()
                .with_staging_ceiling(4)
            })
            .collect::<Vec<_>>();
        let members = listeners
            .iter()
            .map(RanklessListener::member)
            .collect::<Vec<_>>();
        let digest = GroupManifest::new(version, members.clone())
            .unwrap()
            .digest();
        std::thread::scope(|scope| {
            for (slot, listener) in listeners.into_iter().enumerate() {
                let members = members.clone();
                let layout = &layout;
                scope.spawn(move || {
                    let timeout = Duration::from_secs(5);
                    let [tp, pp, dcp] = listener
                        .connect_model_scopes(
                            members,
                            layout,
                            ModelScopes::Context(ContextParallelLayout {
                                tensor: 4,
                                prefill: 1,
                                decode: 2,
                            }),
                            timeout,
                            timeout,
                        )
                        .unwrap();
                    assert_eq!((tp.world(), pp.world(), dcp.world()), (4, 2, 2));
                    assert_eq!(
                        (tp.slot(), pp.slot(), dcp.slot()),
                        (slot % 4, slot / 4, slot % 2)
                    );
                    assert_eq!(dcp.manifest_digest(), Some(digest));
                    assert_eq!(dcp.device_slot(layout[slot ^ 1]), Some((slot ^ 1) % 2));
                    assert_eq!(dcp.device_slot(layout[slot ^ 2]), None);
                    let reservation = tp.requests.admit(3).unwrap();
                    assert!(dcp.requests.admit(2).is_none());
                    drop(reservation);

                    std::thread::scope(|axes| {
                        let tensor = axes.spawn(|| {
                            tp.execute(
                                Collective::AllReduce(DataType::Int32, ReduceOp::Sum),
                                &(slot as i32).to_ne_bytes(),
                            )
                            .unwrap()
                        });
                        let pipeline = axes.spawn(|| {
                            pp.execute(Collective::AllGather(DataType::Uint8), &[slot as u8])
                                .unwrap()
                        });
                        let context = dcp
                            .execute(Collective::AllGather(DataType::Uint8), &[slot as u8])
                            .unwrap();
                        let pair_start = (slot & !1) as u8;
                        assert_eq!(context, [pair_start, pair_start + 1]);
                        assert_eq!(
                            pipeline.join().unwrap(),
                            [(slot % 4) as u8, (slot % 4 + 4) as u8]
                        );
                        let total = 6 + 16 * (slot / 4) as i32;
                        assert_eq!(tensor.join().unwrap(), total.to_ne_bytes());
                    });
                });
            }
        });
    }

    #[test]
    fn prefill_and_full_decode_context_use_distinct_ordered_scopes() {
        let layout = (0..8)
            .map(|slot| DeviceId::new(NodeId::from_bytes([slot; 16]), 0))
            .collect::<Vec<_>>();
        let version = GroupVersion {
            group: GroupId(NodeId::from_bytes([17; 16])),
            epoch: 3,
        };
        let listeners = layout
            .iter()
            .enumerate()
            .map(|(slot, &device)| {
                RanklessListener::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    [slot as u8; 16],
                    WorkerGrant {
                        version,
                        device,
                        incarnation: 1,
                        fence: 1,
                    },
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let members = listeners
            .iter()
            .map(RanklessListener::member)
            .collect::<Vec<_>>();
        let digest = GroupManifest::new(version, members.clone())
            .unwrap()
            .digest();
        let context = ContextParallelLayout {
            tensor: 2,
            prefill: 2,
            decode: 4,
        };
        assert!(
            !ContextParallelLayout {
                decode: 3,
                ..context
            }
            .valid(8)
        );
        std::thread::scope(|workers| {
            for (slot, listener) in listeners.into_iter().enumerate() {
                let layout = &layout;
                let members = members.clone();
                workers.spawn(move || {
                    let timeout = Duration::from_secs(5);
                    let groups = listener
                        .connect_model_scopes::<4>(
                            members,
                            layout,
                            ModelScopes::Context(context),
                            timeout,
                            timeout,
                        )
                        .unwrap();
                    let stage_start = ((slot / 4) * 4) as u8;
                    let slot = slot as u8;
                    let expected = [
                        vec![slot & !1, (slot & !1) + 1],
                        vec![slot % 4, slot % 4 + 4],
                        vec![
                            stage_start,
                            stage_start + 2,
                            stage_start + 1,
                            stage_start + 3,
                        ],
                        vec![stage_start + slot % 2, stage_start + slot % 2 + 2],
                    ];
                    std::thread::scope(|axes| {
                        for (group, ranks) in groups.into_iter().zip(expected) {
                            axes.spawn(move || {
                                assert_eq!(group.manifest_digest(), Some(digest));
                                assert_eq!(ranks[group.slot()], slot);
                                let gathered = group
                                    .execute(Collective::AllGather(DataType::Uint8), &[slot])
                                    .unwrap();
                                assert_eq!(gathered, ranks);
                            });
                        }
                    });
                });
            }
        });
    }

    #[test]
    fn experts_span_data_replicas_within_each_pipeline_stage() {
        let layout = (0..8)
            .map(|slot| DeviceId::new(NodeId::from_bytes([slot; 16]), 0))
            .collect::<Vec<_>>();
        let version = GroupVersion {
            group: GroupId(NodeId::from_bytes([19; 16])),
            epoch: 2,
        };
        let listeners = layout
            .iter()
            .enumerate()
            .map(|(slot, &device)| {
                RanklessListener::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    [slot as u8; 16],
                    WorkerGrant {
                        version,
                        device,
                        incarnation: 1,
                        fence: 1,
                    },
                )
                .unwrap()
                .with_staging_ceiling(4)
            })
            .collect::<Vec<_>>();
        let members = listeners
            .iter()
            .map(RanklessListener::member)
            .collect::<Vec<_>>();
        let digest = GroupManifest::new(version, members.clone())
            .unwrap()
            .digest();
        let expert = ExpertParallelLayout {
            context: ContextParallelLayout {
                tensor: 2,
                prefill: 1,
                decode: 1,
            },
            data: 2,
        };
        assert!(!ModelScopes::Expert(ExpertParallelLayout { data: 3, ..expert }).valid(8));
        std::thread::scope(|workers| {
            for (slot, listener) in listeners.into_iter().enumerate() {
                let layout = &layout;
                let members = members.clone();
                workers.spawn(move || {
                    let timeout = Duration::from_secs(5);
                    let [tp, pp, _, _, dp, ep] = listener
                        .connect_model_scopes::<6>(
                            members,
                            layout,
                            ModelScopes::Expert(expert),
                            timeout,
                            timeout,
                        )
                        .unwrap();
                    let reservation = dp.requests.admit(3).unwrap();
                    assert!(ep.requests.admit(2).is_none());
                    drop(reservation);
                    let slot = slot as u8;
                    let replica = slot & !3;
                    let stage = slot & 2;
                    let local = slot & 3;
                    let expected = [
                        vec![replica + stage, replica + stage + 1],
                        vec![replica + slot % 2, replica + slot % 2 + 2],
                        vec![local, local + 4],
                        vec![stage, stage + 1, stage + 4, stage + 5],
                    ];
                    std::thread::scope(|axes| {
                        for (group, ranks) in [tp, pp, dp, ep].into_iter().zip(expected) {
                            axes.spawn(move || {
                                assert_eq!(group.manifest_digest(), Some(digest));
                                assert_eq!(ranks[group.slot()], slot);
                                assert_eq!(
                                    group
                                        .execute(Collective::AllGather(DataType::Uint8), &[slot])
                                        .unwrap(),
                                    ranks,
                                );
                            });
                        }
                    });
                });
            }
        });
    }

    #[test]
    fn mixed_axes_have_distinct_peers_and_share_the_grant_staging_budget() {
        let layout = [2, 1, 4, 3].map(|host| DeviceId::new(NodeId::from_bytes([host; 16]), 0));
        let version = GroupVersion {
            group: GroupId(NodeId::from_bytes([9; 16])),
            epoch: 1,
        };
        let listeners = layout
            .iter()
            .enumerate()
            .map(|(slot, &device)| {
                RanklessListener::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    [slot as u8; 16],
                    WorkerGrant {
                        version,
                        device,
                        incarnation: 1,
                        fence: 1,
                    },
                )
                .unwrap()
                .with_staging_ceiling(4)
            })
            .collect::<Vec<_>>();
        let members = listeners
            .iter()
            .map(RanklessListener::member)
            .collect::<Vec<_>>();
        let digest = GroupManifest::new(version, members.clone())
            .unwrap()
            .digest();
        std::thread::scope(|scope| {
            for (slot, listener) in listeners.into_iter().enumerate() {
                let members = members.clone();
                scope.spawn(move || {
                    let timeout = Duration::from_secs(5);
                    let (tp, pp) = listener
                        .connect_axes(members, &layout, 2, timeout, timeout)
                        .unwrap();
                    assert_eq!((tp.slot(), pp.slot()), (slot % 2, slot / 2));
                    assert_eq!((tp.world(), pp.world()), (2, 2));
                    assert_eq!(tp.manifest_digest(), Some(digest));
                    assert_eq!(pp.manifest_digest(), Some(digest));
                    assert_eq!(tp.device_slot(layout[slot ^ 1]), Some((slot ^ 1) % 2));
                    assert_eq!(pp.device_slot(layout[slot ^ 2]), Some((slot ^ 2) / 2));
                    assert_eq!(tp.device_slot(layout[slot ^ 2]), None);
                    assert_eq!(pp.device_slot(layout[slot ^ 1]), None);
                    let reservation = tp.requests.admit(3).unwrap();
                    assert!(pp.requests.admit(2).is_none());
                    drop(reservation);
                    assert!(pp.requests.admit(4).is_some());

                    let reduction = tp
                        .execute(
                            Collective::AllReduce(DataType::Int32, ReduceOp::Sum),
                            &(slot as i32).to_ne_bytes(),
                        )
                        .unwrap();
                    assert_eq!(
                        reduction,
                        (if slot < 2 { 1_i32 } else { 5_i32 }).to_ne_bytes()
                    );
                    if pp.slot() == 0 {
                        pp.send(1, DataType::Uint8, vec![slot as u8]).unwrap();
                        assert_eq!(
                            pp.recv(1, DataType::Uint8, 1).unwrap(),
                            vec![slot as u8 + 2]
                        );
                    } else {
                        assert_eq!(
                            pp.recv(0, DataType::Uint8, 1).unwrap(),
                            vec![slot as u8 - 2]
                        );
                        pp.send(0, DataType::Uint8, vec![slot as u8]).unwrap();
                    }
                    let reduction = pp
                        .execute(
                            Collective::AllReduce(DataType::Int32, ReduceOp::Sum),
                            &(slot as i32).to_ne_bytes(),
                        )
                        .unwrap();
                    assert_eq!(reduction, (2 + 2 * (slot % 2) as i32).to_ne_bytes());
                });
            }
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn striped_pipeline_disconnect_preserves_other_committed_scopes() {
        let layout = std::array::from_fn::<_, 4, _>(|slot| {
            DeviceId::new(
                NodeId::from_bytes([(slot / 2 + 1) as u8; 16]),
                (slot % 2) as u32,
            )
        });
        let version = GroupVersion {
            group: GroupId(NodeId::from_bytes([42; 16])),
            epoch: 3,
        };
        let listeners: Vec<_> = layout
            .iter()
            .enumerate()
            .map(|(slot, &device)| {
                let address = ([127, 0, 0, (slot / 2 + 1) as u8], 0).into();
                let grant = WorkerGrant {
                    version,
                    device,
                    incarnation: 1,
                    fence: 1,
                };
                let mut listener =
                    RanklessListener::bind(address, [slot as u8; 16], grant).unwrap();
                listener.listener.direct_tcp_stripes = 4;
                listener
            })
            .collect();
        let members: Vec<_> = listeners.iter().map(RanklessListener::member).collect();
        let finished_scopes = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|work| {
            for (slot, listener) in listeners.into_iter().enumerate() {
                let members = members.clone();
                let finished_scopes = &finished_scopes;
                work.spawn(move || {
                    let timeout = Duration::from_secs(5);
                    let (tp, pp) = listener
                        .connect_axes(members, &layout, 2, timeout, timeout)
                        .unwrap();
                    let peer = 1 - pp.slot();
                    assert!(tp.link(1 - tp.slot()).direct_stripes.is_empty());
                    assert_eq!(pp.link(peer).direct_stripes.len(), 3);

                    let exchange = |value| {
                        let bytes = crate::peer::MIN_DIRECT_STRIPE_BYTES + 15;
                        if pp.slot() == 0 {
                            pp.send(peer, DataType::Uint8, vec![value; bytes]).unwrap();
                            assert_eq!(pp.recv(peer, DataType::Uint8, 1).unwrap(), [value]);
                        } else {
                            assert_eq!(
                                pp.recv(peer, DataType::Uint8, bytes).unwrap(),
                                vec![value; bytes],
                            );
                            pp.send(peer, DataType::Uint8, vec![value]).unwrap();
                        }
                    };
                    exchange(3 + (slot % 2) as u8);
                    if slot == 0 {
                        pp.cancel();
                    } else if slot == 2 {
                        assert!(pp.recv(peer, DataType::Uint8, 1).is_err());
                    }
                    let first = (slot & !1) as u8;
                    assert_eq!(
                        tp.execute(Collective::AllGather(DataType::Uint8), &[slot as u8])
                            .unwrap(),
                        [first, first + 1],
                    );
                    if slot % 2 == 1 {
                        exchange(99);
                    }
                    finished_scopes.lock().unwrap().push((tp, pp));
                });
            }
        });
    }
}
