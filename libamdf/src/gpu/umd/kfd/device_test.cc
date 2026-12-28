// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/device.h"

#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/device.h"
#include "libamdf/src/gpu/umd/kfd/hdp.h"
#include "libamdf/src/gpu/umd/kfd/instance.h"
#include "libamdf/src/gpu/umd/kfd/memory_lock.h"
#include "libamdf/src/gpu/umd/kfd/topology.h"
#include "libamdf/src/platform/linux/endpoint.h"
#include "libamdf/src/platform/linux/host_cache.h"

namespace {

struct FakeState {
  // Whether the simulated GPU reports integrated package identity.
  bool integrated = false;
  // Physical VRAM capacity reported by topology discovery.
  uint64_t vram_total_byte_length = 0;
  // Host-visible VRAM capacity reported by topology discovery.
  uint64_t vram_visible_byte_length = 0;
  // Initialized GTT manager capacity reported by topology discovery.
  uint64_t gtt_byte_length = 0;
  // Connection-wide lock borrowed by devices created in this test.
  amdf_gpu_kfd_memory_lock_t memory_lock = {};
  // Number of outstanding allocations made through the counting allocator.
  uint32_t live_allocation_count = 0;
};

FakeState* current_state = nullptr;

void* AMDF_CALL Allocate(void* user_data, uint64_t byte_length,
                         uint64_t minimum_alignment) {
  auto* state = static_cast<FakeState*>(user_data);
  const amdf_allocator_t system = amdf_allocator_system();
  void* allocation =
      system.allocate(system.user_data, byte_length, minimum_alignment);
  if (allocation != nullptr) {
    ++state->live_allocation_count;
  }
  return allocation;
}

void AMDF_CALL Free(void* user_data, void* allocation) {
  if (allocation == nullptr) {
    return;
  }
  auto* state = static_cast<FakeState*>(user_data);
  EXPECT_NE(state->live_allocation_count, 0u);
  --state->live_allocation_count;
  const amdf_allocator_t system = amdf_allocator_system();
  system.free(system.user_data, allocation);
}

extern "C" amdf_gpu_kfd_memory_lock_t* __wrap_amdf_gpu_kfd_instance_memory_lock(
    amdf_gpu_umd_instance_t* instance) {
  (void)instance;
  return &current_state->memory_lock;
}

extern "C" int __wrap_amdf_gpu_kfd_instance_descriptor(
    const amdf_gpu_umd_instance_t* instance) {
  (void)instance;
  return 17;
}

extern "C" amdf_status_t __wrap_amdf_gpu_kfd_topology_initialize(
    const amdf_platform_endpoint_t* endpoint, amdf_allocator_t host_allocator,
    amdf_gpu_kfd_topology_t* out_topology) {
  (void)endpoint;
  (void)host_allocator;
  std::memset(out_topology, 0, sizeof(*out_topology));
  out_topology->vram.total_byte_length = current_state->vram_total_byte_length;
  out_topology->vram.visible_byte_length =
      current_state->vram_visible_byte_length;
  out_topology->gtt_byte_length = current_state->gtt_byte_length;
  out_topology->virtual_address.begin = UINT64_C(0x10000);
  out_topology->virtual_address.end = UINT64_C(1) << 48;
  out_topology->virtual_address.alignment = 4096;
  out_topology->virtual_address.fragment_size = 4096;
  return AMDF_STATUS_OK;
}

extern "C" amdf_status_t __wrap_amdf_linux_host_cache_query_line_size(
    uint32_t* out_line_size) {
  *out_line_size = 64;
  return AMDF_STATUS_OK;
}

extern "C" amdf_status_t __wrap_amdf_gpu_kfd_instance_prepare_vm(
    amdf_gpu_umd_instance_t* instance, amdf_platform_endpoint_t* endpoint,
    amdf_gpu_kfd_topology_t* topology, size_t page_size,
    int* out_render_descriptor) {
  (void)instance;
  (void)endpoint;
  (void)page_size;
  topology->integrated = current_state->integrated;
  topology->memory_features = amdf_gpu_kfd_topology_memory_features(
      topology, current_state->integrated);
  *out_render_descriptor = 19;
  return AMDF_STATUS_OK;
}

extern "C" amdf_status_t __wrap_amdf_gpu_kfd_hdp_create(
    amdf_gpu_umd_device_t* device, amdf_gpu_kfd_hdp_t** out_hdp) {
  (void)device;
  *out_hdp = nullptr;
  return AMDF_STATUS_OK;
}

class KfdDeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    current_state = &state_;
    ASSERT_EQ(amdf_gpu_kfd_memory_lock_initialize(&state_.memory_lock), 0);
    endpoint_.info.id.words[0] = UINT64_C(0x1234);
    allocator_ = {
        .user_data = &state_,
        .allocate = Allocate,
        .free = Free,
    };
  }

  void TearDown() override {
    EXPECT_EQ(state_.live_allocation_count, 0u);
    amdf_gpu_kfd_memory_lock_deinitialize(&state_.memory_lock);
    current_state = nullptr;
  }

  FakeState state_ = {};
  amdf_platform_endpoint_t endpoint_ = {};
  amdf_allocator_t allocator_ = {};
};

TEST_F(KfdDeviceTest, DiscreteDeviceReportsDedicatedLocalCapacity) {
  state_.integrated = false;
  state_.vram_total_byte_length = UINT64_C(24) << 30;
  state_.vram_visible_byte_length = UINT64_C(24) << 30;
  state_.gtt_byte_length = UINT64_C(32) << 30;

  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(amdf_gpu_umd_device_create(nullptr, &endpoint_, allocator_,
                                       AMDF_NATIVE_LIFETIME_PROCESS, &device,
                                       &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES);
  EXPECT_EQ(result.memory.capacity_byte_length, UINT64_C(24) << 30);
  EXPECT_NE(result.features & AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY, 0u);
  ASSERT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

TEST_F(KfdDeviceTest,
       IntegratedDeviceWithCarvedOutVramReportsDedicatedLocalCapacity) {
  state_.integrated = true;
  state_.vram_total_byte_length = UINT64_C(96) << 30;
  state_.vram_visible_byte_length = UINT64_C(96) << 30;
  state_.gtt_byte_length = UINT64_C(16) << 30;

  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(amdf_gpu_umd_device_create(nullptr, &endpoint_, allocator_,
                                       AMDF_NATIVE_LIFETIME_PROCESS, &device,
                                       &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES);
  EXPECT_EQ(result.memory.capacity_byte_length, UINT64_C(96) << 30);
  EXPECT_EQ(
      result.features & (AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY |
                         AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY),
      AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY |
          AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY);
  ASSERT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

TEST_F(KfdDeviceTest,
       IntegratedDeviceWithEqualVramAndGttReportsDedicatedLocalCapacity) {
  state_.integrated = true;
  state_.vram_total_byte_length = UINT64_C(64) << 30;
  state_.vram_visible_byte_length = UINT64_C(64) << 30;
  state_.gtt_byte_length = UINT64_C(64) << 30;

  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(amdf_gpu_umd_device_create(nullptr, &endpoint_, allocator_,
                                       AMDF_NATIVE_LIFETIME_PROCESS, &device,
                                       &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES);
  EXPECT_EQ(result.memory.capacity_byte_length, UINT64_C(64) << 30);
  EXPECT_NE(result.features & AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY, 0u);
  ASSERT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

TEST_F(KfdDeviceTest,
       IntegratedDeviceWithoutDedicatedVramUsesSystemBackedScope) {
  state_.integrated = true;
  state_.vram_total_byte_length = UINT64_C(512) << 20;
  state_.vram_visible_byte_length = UINT64_C(512) << 20;
  state_.gtt_byte_length = UINT64_C(64) << 30;

  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(amdf_gpu_umd_device_create(nullptr, &endpoint_, allocator_,
                                       AMDF_NATIVE_LIFETIME_PROCESS, &device,
                                       &result),
            AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES |
                                     AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED);
  EXPECT_EQ(result.memory.capacity_byte_length, 0u);
  EXPECT_EQ(result.features & AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY, 0u);
  ASSERT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

}  // namespace
