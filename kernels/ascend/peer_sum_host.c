#include <acl/acl.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern uint32_t aclrtlaunch_plait_ascend_peer_bf16_sum(
    uint32_t blocks, aclrtStream stream, void *left, void *right, void *output, uint32_t elements);

typedef struct {
    aclrtDrvMemHandle physical;
    void *address;
    int32_t device;
    bool acquired;
    bool mapped;
} peer_mapping;

static aclError get_mapping_size(aclrtPhysicalMemProp *properties, size_t requested, size_t *bytes) {
    size_t granularity = 0;
    aclError status = aclrtMemGetAllocationGranularity(
        properties, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity);
    if (status != ACL_SUCCESS) return status;
    if (granularity == 0 || requested == 0 || requested > SIZE_MAX - (granularity - 1)) {
        return -EINVAL;
    }
    *bytes = ((requested + granularity - 1) / granularity) * granularity;
    return ACL_SUCCESS;
}

static void close_mapping(peer_mapping *mapping) {
    if (!mapping) return;
    if (aclrtSetDevice(mapping->device) == ACL_SUCCESS) {
        if (mapping->mapped) aclrtUnmapMem(mapping->address);
        if (mapping->address) aclrtReleaseMemAddress(mapping->address);
        if (mapping->acquired) aclrtFreePhysical(mapping->physical);
    }
    free(mapping);
}

static aclError map(peer_mapping *mapping, size_t bytes) {
    aclError status = aclrtReserveMemAddress(&mapping->address, bytes, 0, NULL, 0);
    if (status == ACL_SUCCESS) {
        status = aclrtMapMem(mapping->address, bytes, 0, mapping->physical, 0);
        mapping->mapped = status == ACL_SUCCESS;
    }
    return status;
}

static aclError peer_setup_status(const char *operation, aclError status) {
    if (status != ACL_SUCCESS && getenv("PLAIT_NCCL_PHASE_LOG")) {
        fprintf(stderr, "Plait Ascend lane: %s failed: %d\n", operation, status);
    }
    return status;
}

int32_t plait_ascend_peer_identity_v1(int32_t device, int32_t *pid, int32_t *physical_device,
                                    uint32_t *vector_cores) {
    aclError status = aclrtSetDevice(device);
    if (status == ACL_SUCCESS) status = aclrtDeviceGetBareTgid(pid);
    if (status == ACL_SUCCESS) status = aclrtGetPhyDevIdByLogicDevId(device, physical_device);
    int64_t cores = 0;
    if (status == ACL_SUCCESS) status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
    if (status != ACL_SUCCESS) return status;
    if (cores <= 0 || cores > UINT32_MAX) return -EINVAL;
    *vector_cores = (uint32_t)cores;
    return ACL_SUCCESS;
}

int32_t plait_ascend_peer_allocate_v1(int32_t device, size_t requested, void **owner,
                                    void **address, uint64_t *shareable, size_t *mapped_bytes) {
    peer_mapping *mapping = calloc(1, sizeof(*mapping));
    if (!mapping) return -ENOMEM;
    mapping->device = device;
    aclrtPhysicalMemProp properties = {
        .handleType = ACL_MEM_HANDLE_TYPE_NONE,
        .allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED,
        .memAttr = ACL_HBM_MEM_NORMAL,
        .location = {.id = (uint32_t)device, .type = ACL_MEM_LOCATION_TYPE_DEVICE},
    };
    size_t bytes = 0;
    aclError status = aclrtSetDevice(device);
    if (status == ACL_SUCCESS) status = get_mapping_size(&properties, requested, &bytes);
    if (status == ACL_SUCCESS) {
        status = aclrtMallocPhysical(&mapping->physical, bytes, &properties, 0);
        mapping->acquired = status == ACL_SUCCESS;
    }
    if (status == ACL_SUCCESS) status = map(mapping, bytes);
    if (status == ACL_SUCCESS) {
        // Keep driver PID validation enabled for every exported allocation.
        status = aclrtMemExportToShareableHandle(mapping->physical, ACL_MEM_HANDLE_TYPE_NONE,
                                                ACL_RT_VMM_EXPORT_FLAG_DEFAULT, shareable);
    }
    if (status != ACL_SUCCESS) {
        close_mapping(mapping);
        return status;
    }
    *owner = mapping;
    *address = mapping->address;
    *mapped_bytes = bytes;
    return ACL_SUCCESS;
}

int32_t plait_ascend_peer_authorize_v1(int32_t device, uint64_t shareable, int32_t pid) {
    aclError status = aclrtSetDevice(device);
    if (status == ACL_SUCCESS) status = aclrtMemSetPidToShareableHandle(shareable, &pid, 1);
    return status;
}

int32_t plait_ascend_peer_import_v1(int32_t device, int32_t peer_physical_device, uint64_t shareable,
                                  size_t bytes, void **owner, void **address) {
    int32_t peer = -1;
    int32_t accessible = 0;
    aclError status = aclrtSetDevice(device);
    if (status != ACL_SUCCESS) return peer_setup_status("bind device", status);
    status = aclrtGetLogicDevIdByPhyDevId(peer_physical_device, &peer);
    if (status != ACL_SUCCESS) return peer_setup_status("resolve peer device", status);
    status = aclrtDeviceCanAccessPeer(&accessible, device, peer);
    if (status != ACL_SUCCESS) return peer_setup_status("query peer access", status);
    if (!accessible || peer == device) return -ENOTSUP;

    peer_mapping *mapping = calloc(1, sizeof(*mapping));
    if (!mapping) return -ENOMEM;
    mapping->device = device;
    // Peer access belongs to the device context and can already be enabled by
    // another communicator. The import and the per-allocation PID list still
    // determine which memory this group can access.
    aclError enabled = aclrtDeviceEnablePeerAccess(peer, 0);
    status = aclrtMemImportFromShareableHandle(shareable, device, &mapping->physical);
    mapping->acquired = status == ACL_SUCCESS;
    if (status != ACL_SUCCESS) peer_setup_status("import physical handle", status);
    if (status != ACL_SUCCESS && enabled != ACL_SUCCESS) peer_setup_status("enable peer access", enabled);
    if (status == ACL_SUCCESS) status = peer_setup_status("map imported address", map(mapping, bytes));
    if (status != ACL_SUCCESS) {
        close_mapping(mapping);
        return status;
    }
    *owner = mapping;
    *address = mapping->address;
    return ACL_SUCCESS;
}

void plait_ascend_peer_close_v1(void *owner) { close_mapping(owner); }

int32_t plait_ascend_peer_copy_v1(int32_t device, void *out, const void *in, size_t bytes, aclrtStream stream) {
    aclError status = aclrtSetDevice(device);
    if (status != ACL_SUCCESS) return status;
    if (!stream) return aclrtMemcpy(out, bytes, in, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE);
    aclmdlRICaptureStatus capture;
    aclmdlRI model;
    status = aclmdlRICaptureGetInfo(stream, &capture, &model);
    if (status != ACL_SUCCESS) return status;
    if (capture != ACL_MODEL_RI_CAPTURE_STATUS_NONE) return -ENOTSUP;
    return aclrtMemcpyAsync(out, bytes, in, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
}

int32_t plait_ascend_peer_wait_v1(int32_t device, aclrtStream stream) {
    aclError status = aclrtSetDevice(device);
    if (status != ACL_SUCCESS) return status;
    return stream ? aclrtSynchronizeStream(stream) : aclrtSynchronizeDevice();
}

int32_t plait_ascend_peer_reduce_v1(int32_t device, uint32_t cores, void *left, void *right,
                                  void *out, uint32_t count, aclrtStream stream) {
    if (count == 0 || count % 16 || !cores) return -EINVAL;
    aclError status = aclrtSetDevice(device);
    if (status != ACL_SUCCESS) return status;
    uint32_t blocks = (count - 1) / 2048 + 1;
    if (blocks > cores) blocks = cores;
    return aclrtlaunch_plait_ascend_peer_bf16_sum(blocks, stream, left, right, out, count);
}
