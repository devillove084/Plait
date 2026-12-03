use std::collections::BTreeMap;
use std::ptr;

use plait_core::group::{GroupError, GroupId, GroupPhase, HostMemory, ResourcePlan, WorkerDemand};
use plait_node::{NodeConfig, RunningNode};

use super::*;
use crate::backend::{BackendError, acl_execution_status};
use crate::peer::Collective;
use crate::{
    DataType, DeviceRuntime, NCCL_INVALID_USAGE, NCCL_REMOTE_ERROR, NCCL_SUCCESS, ReduceOp,
    ncclAllReduce, ncclCommGetAsyncError,
};

struct UncorrectableAclEcc;

impl DeviceRuntime for UncorrectableAclEcc {
    fn copy_host_to_device(&self, _: u64, _: &[u8]) -> Result<(), BackendError> {
        panic!("the failed collective must never upload");
    }

    fn copy_device_to_host(&self, _: u64, _: &mut [u8]) -> Result<(), BackendError> {
        panic!("the failed collective must never download");
    }

    fn synchronize_stream(&self, _: u64) -> Result<(), BackendError> {
        acl_execution_status("aclrtSynchronizeStream", 507054)
    }
}

async fn apply(control: &mut Rendezvous, action: GroupAction) {
    control
        .apply(&GroupOperation {
            id: OpId::new(NodeId::random(), 1),
            action,
        })
        .await
        .unwrap();
}

fn prepare(device: DeviceId, group: GroupId) -> GroupAction {
    GroupAction::Prepare {
        group,
        expected_epoch: 0,
        resources: ResourcePlan {
            workers: BTreeMap::from([(
                device,
                WorkerDemand {
                    incarnation: 1,
                    device_bytes: 8,
                },
            )]),
            hosts: BTreeMap::from([(
                device.node,
                HostMemory {
                    bytes: 8,
                    pinned_bytes: 0,
                },
            )]),
        },
    }
}

async fn active(control: &mut Rendezvous, device: DeviceId) -> (GroupView, Arc<PeerGroup>) {
    let version = GroupVersion {
        group: GroupId(NodeId::random()),
        epoch: 1,
    };
    apply(control, prepare(device, version.group)).await;
    let grant = control.view(version).await.unwrap().grants[0];
    let loopback = "127.0.0.1:0".parse().unwrap();
    let listener = RanklessListener::bind(loopback, *NodeId::random().as_bytes(), grant).unwrap();
    apply(control, GroupAction::PublishEndpoint(listener.member())).await;
    let manifest = control.view(version).await.unwrap().manifest.unwrap();
    let digest = manifest.digest();
    let peer_timeout = Duration::from_secs(5);
    let group = listener
        .connect(
            manifest.members,
            Some(&[device]),
            peer_timeout,
            peer_timeout,
        )
        .unwrap();
    apply(
        control,
        GroupAction::Ready {
            grant,
            manifest: digest,
        },
    )
    .await;
    apply(control, GroupAction::Activate(version)).await;
    (control.view(version).await.unwrap(), group)
}

#[tokio::test]
async fn uncorrectable_ecc_revokes_only_its_grant_and_keeps_the_device_fenced() {
    let trace = std::env::var_os("PLAIT_TLC_ECC_GRANT_TRACE").is_some();
    let host = NodeId::random();
    let mut config = NodeConfig::bootstrap(host, "127.0.0.1:0", BTreeMap::new());
    config.advertise_devices = false;
    let node = RunningNode::start(config).await.unwrap();
    let listen = "127.0.0.1:0".parse().unwrap();
    let seeds = vec![node.addr().parse().unwrap()];
    let mut control = Rendezvous::new(listen, seeds.clone()).await.unwrap();
    apply(
        &mut control,
        GroupAction::SetHostMemory {
            host,
            capacity: HostMemory {
                bytes: 64,
                pinned_bytes: 0,
            },
        },
    )
    .await;
    let [device, neighbor_device] = [0, 1].map(|ordinal| DeviceId::new(host, ordinal));
    for device in [device, neighbor_device] {
        apply(
            &mut control,
            GroupAction::RegisterWorker {
                device,
                incarnation: 1,
                device_bytes: 16,
            },
        )
        .await;
    }
    let (before, group) = active(&mut control, device).await;
    let (neighbor, neighbor_comm) = active(&mut control, neighbor_device).await;
    let grant = before.grants[0];
    assert_eq!(before.phase, GroupPhase::Active);
    if trace {
        println!(
            "PLAIT_TLC_ECC_GRANT_TRACE [event |-> \"running\", phase |-> \"{:?}\", fence |-> {}]",
            before.phase, grant.fence
        );
    }

    let (notify, _closes) = mpsc::channel(1);
    group.watch_grant(Arc::new(GrantReporter {
        notify,
        listen,
        seeds,
        operation: GroupOperation {
            id: OpId::new(NodeId::random(), 1),
            action: WorkerFaultEvidence::Granted(grant).report(DeviceFailureScope::Device),
        },
        attempted: OnceLock::new(),
    }));
    let (status, async_status, output) = tokio::task::spawn_blocking(move || {
        let mut comm = Comm::with_peers(group, 0, 1, 0, Box::new(UncorrectableAclEcc));
        let mut output = [0xA5_u8];
        let status = ncclAllReduce(
            [1_u8].as_ptr().cast(),
            output.as_mut_ptr().cast(),
            1,
            DataType::Uint8 as i32,
            ReduceOp::Sum as i32,
            &mut comm,
            ptr::null_mut(),
        );
        let mut async_status = NCCL_SUCCESS;
        assert_eq!(
            ncclCommGetAsyncError(&comm, &mut async_status),
            NCCL_SUCCESS
        );
        (status, async_status, output)
    })
    .await
    .unwrap();
    assert_eq!(status, NCCL_INVALID_USAGE);
    assert_eq!(async_status, NCCL_REMOTE_ERROR);
    assert_eq!(output, [0xA5]);
    let revoked = control.view(before.version).await.unwrap();
    assert_eq!(revoked.phase, GroupPhase::Revoked);
    assert_eq!(revoked.grant_status(grant), GrantStatus::Ended);
    assert!(revoked.released.is_empty());
    let worker = control
        .call(|client, voter| Box::pin(client.query_group(voter, GroupLookup::Worker(device))))
        .await;
    let GroupReply::Worker(Some(worker)) = worker else {
        panic!("expected the failed worker's reservation");
    };
    assert_eq!(worker.grant, Some(grant));
    if trace {
        println!(
            "PLAIT_TLC_ECC_GRANT_TRACE [event |-> \"ecc\", phase |-> \"{:?}\", grant |-> \"{:?}\", reservations |-> {}, status |-> {status}, asyncStatus |-> {async_status}, output |-> {}]",
            revoked.phase,
            revoked.grant_status(grant),
            revoked.grants.len() - revoked.released.len(),
            output[0]
        );
    }

    let other = control.view(neighbor.version).await.unwrap();
    assert_eq!(other.phase, GroupPhase::Active);
    assert_eq!(other.grant_status(neighbor.grants[0]), GrantStatus::Held);
    let neighbor_output = neighbor_comm
        .execute(Collective::AllGather(DataType::Uint8), &[42])
        .unwrap();
    assert_eq!(neighbor_output, [42]);
    if trace {
        println!(
            "PLAIT_TLC_ECC_GRANT_TRACE [event |-> \"neighbor\", phase |-> \"{:?}\", grant |-> \"{:?}\", output |-> {}]",
            other.phase,
            other.grant_status(neighbor.grants[0]),
            neighbor_output[0]
        );
    }

    apply(&mut control, GroupAction::Release(grant)).await;
    let released = control.view(before.version).await.unwrap();
    assert_eq!(released.grant_status(grant), GrantStatus::Ended);
    assert_eq!(released.released, [device].into_iter().collect());
    let reuse = GroupOperation {
        id: OpId::new(NodeId::random(), 1),
        action: prepare(device, GroupId(NodeId::random())),
    };
    let denied = control
        .call(|client, voter| {
            let reuse = reuse.clone();
            Box::pin(async move { client.apply_group(voter, &reuse).await })
        })
        .await;
    assert_eq!(denied, Err(GroupError::WorkerDraining(device)));
    if trace {
        println!(
            "PLAIT_TLC_ECC_GRANT_TRACE [event |-> \"release\", reservations |-> {}, reuse |-> \"{}\"]",
            released.grants.len() - released.released.len(),
            if denied.is_err() {
                "denied"
            } else {
                "accepted"
            }
        );
    }
}
