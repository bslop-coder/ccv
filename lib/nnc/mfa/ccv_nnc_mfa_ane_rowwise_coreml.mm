#include "ccv_nnc_mfa_ane_rowwise_coreml.hpp"

#include "ccv_nnc_mfa_error.hpp"

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#if __has_include(<IOSurface/IOSurface.h>)
#import <IOSurface/IOSurface.h>
#else
#import <IOSurface/IOSurfaceRef.h>
#endif
#import <Metal/Metal.h>
#import <objc/message.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mach/vm_page_size.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
mtl_command_batch_t* ccv_nnc_stream_context_start_command_batch(ccv_nnc_stream_context_t* const stream_context);
void ccv_nnc_stream_context_finish_command_batch(ccv_nnc_stream_context_t* const stream_context, mtl_command_batch_t* command_batch);
void ccv_nnc_stream_context_finish_mps_command_buffer(ccv_nnc_stream_context_t* const stream_context, id command_buffer);
void ccv_nnc_stream_context_commit(ccv_nnc_stream_context_t* const stream_context);
id ccv_nnc_stream_context_finish_command_batch_encoding_and_return_mps_command_buffer(
    ccv_nnc_stream_context_t* const stream_context,
    mtl_command_batch_t* command_batch);
}

namespace {

constexpr MTLResourceOptions kSharedResourceOptions = MTLResourceStorageModeShared;
constexpr size_t kANEActivationSurfaceCacheLimitBytes = 512 * 1024 * 1024;
constexpr size_t kANEWeightSurfaceCacheLimitBytes = 384 * 1024 * 1024;
constexpr size_t kANEOutputSurfaceCacheLimitBytes = 384 * 1024 * 1024;
constexpr size_t kANEScratchBufferAlignment = 16 * 1024;
constexpr uint32_t kFastFenceLaneCount = 1;
constexpr uint32_t kANEMinSplitM = 512;
constexpr uint32_t kANESmallM = 1024;
constexpr uint32_t kANEDirectKLimitAt512M = 3072;
constexpr uint32_t kANEDirectKLimitAt1024M = 2560;
constexpr uint32_t kANEDirectKLimit = 2688;

static size_t align_up(const size_t value, const size_t alignment) noexcept
{
  return (value + alignment - 1) & ~(alignment - 1);
}

// Keep each static K partition below the measured ANE matmul performance cliff.
static uint32_t select_matmul_k_split(const uint32_t M, const uint32_t N, const uint32_t K) noexcept
{
  if (M > kANESmallM) {
    if (K == 6144) return (N >= 16384) ? 3 : 2;
    if (K == 16384) return 4;
  }
  if (M < kANEMinSplitM)
    return 1;
  const uint32_t direct_k_limit = M == kANEMinSplitM ? kANEDirectKLimitAt512M :
      (M <= kANESmallM ? kANEDirectKLimitAt1024M : kANEDirectKLimit);
  if (K <= direct_k_limit)
    return 1;
  if (K <= direct_k_limit * 2 && (K % 2) == 0)
    return 2;
  if (K <= direct_k_limit * 4 && (K % 4) == 0)
    return 4;
  if (K <= direct_k_limit * 8 && (K % 8) == 0)
    return 8;
  if ((K % 4) == 0)
    return 4;
  if ((K % 2) == 0)
    return 2;
  return 1;
}

static void set_error(char* const error_out, const size_t error_out_size, const std::string& error)
{
  if (!error_out || error_out_size == 0)
    return;
  if (error.empty()) {
    error_out[0] = '\0';
    return;
  }
  const size_t copy_size = std::min(error_out_size - 1, error.size());
  memcpy(error_out, error.data(), copy_size);
  error_out[copy_size] = '\0';
}

static inline id<MTLCommandBuffer> bridge_command_buffer(mtl_command_buffer_t* const command_buffer)
{
  return (__bridge id<MTLCommandBuffer>)(void*)command_buffer;
}

static std::string describe_nserror(NSError* const error)
{
  if (!error)
    return "unknown error";
  return std::string([[error description] UTF8String]);
}

static size_t bytes_per_ml_datatype(const MLMultiArrayDataType dt)
{
  switch (dt) {
    case MLMultiArrayDataTypeDouble:
      return sizeof(double);
    case MLMultiArrayDataTypeFloat32:
      return sizeof(float);
    case MLMultiArrayDataTypeFloat16:
      return sizeof(uint16_t);
    case MLMultiArrayDataTypeInt32:
      return sizeof(int32_t);
    case MLMultiArrayDataTypeInt8:
      return sizeof(int8_t);
    default:
      return 0;
  }
}

static OSType pixel_format_for_ml_datatype(const MLMultiArrayDataType dt)
{
  switch (dt) {
    case MLMultiArrayDataTypeInt8:
      return kCVPixelFormatType_OneComponent8;
    case MLMultiArrayDataTypeFloat16:
      return kCVPixelFormatType_OneComponent16Half;
    default:
      return 0;
  }
}

static NSArray<NSNumber*>* make_shape(const NSInteger d0, const NSInteger d1, const NSInteger d2, const NSInteger d3)
{
  return @[@(d0), @(d1), @(d2), @(d3)];
}

static bool output_backing_key_supported(void)
{
  return [[MLPredictionOptions class] instancesRespondToSelector:NSSelectorFromString(@"setOutputBackings:")];
}

static CVPixelBufferRef create_pixel_buffer_for_dimensions(
    const size_t width,
    const size_t height,
    const MLMultiArrayDataType dt,
    std::string* const error_out)
{
  const size_t bytes_per_element = bytes_per_ml_datatype(dt);
  const OSType pixel_format = pixel_format_for_ml_datatype(dt);
  if (!width || !height || !bytes_per_element || !pixel_format) {
    if (error_out)
      *error_out = "unsupported pixel buffer configuration";
    return nullptr;
  }
  NSDictionary* const attrs = @{
    (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
    (id)kCVPixelBufferMetalCompatibilityKey : @YES,
  };
  CVPixelBufferRef pixel_buffer = nullptr;
  const CVReturn rc = CVPixelBufferCreate(kCFAllocatorDefault, width, height, pixel_format, (__bridge CFDictionaryRef)attrs, &pixel_buffer);
  if (rc != kCVReturnSuccess || !pixel_buffer) {
    if (error_out)
      *error_out = "CVPixelBufferCreate failed (" + std::to_string((int)rc) + ")";
    return nullptr;
  }
  // The Metal transforms, weight blit, and coherence ranges all assume packed
  // rows. Core Video can add padding (for example, 32 int8 values use 64 bytes).
  // Reject that layout before caching or encoding so GEMM falls back to Metal.
  const size_t row_bytes = CVPixelBufferGetBytesPerRow(pixel_buffer);
  if (row_bytes != width * bytes_per_element) {
    if (error_out)
      *error_out = "CoreML rowwise surface requires packed rows: logical row bytes " +
          std::to_string(width * bytes_per_element) + ", physical row bytes " + std::to_string(row_bytes);
    CFRelease(pixel_buffer);
    return nullptr;
  }
  return pixel_buffer;
}

static MLMultiArray* create_multiarray_with_pixel_buffer(
    CVPixelBufferRef const pixel_buffer,
    NSArray<NSNumber*>* const shape,
    std::string* const error_out)
{
  @try {
    return [[[MLMultiArray alloc] initWithPixelBuffer:pixel_buffer shape:shape] autorelease];
  } @catch (NSException* exception) {
    if (error_out)
      *error_out = exception.reason ? std::string(exception.reason.UTF8String) : "initWithPixelBuffer failed";
    return nil;
  }
}

static mtl_buffer_t* create_surface_buffer(mtl_device_t* const device, IOSurfaceRef const surface, const size_t bytes)
{
  if (!surface)
    return nullptr;
  void* const base_address = IOSurfaceGetBaseAddress(surface);
  return device->newBuffer(base_address, bytes, kSharedResourceOptions, nil);
}

struct CompiledProgram {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  CFTypeRef model;
  CFTypeRef x_name;
  CFTypeRef w_name;
  CFTypeRef y_name;

  ~CompiledProgram()
  {
    if (model)
      CFRelease(model);
    if (x_name)
      CFRelease(x_name);
    if (w_name)
      CFRelease(w_name);
    if (y_name)
      CFRelease(y_name);
  }
};

struct ProgramKey {
  uint32_t M;
  uint32_t N;
  uint32_t K;

  bool operator==(const ProgramKey& other) const noexcept
  {
    return M == other.M && N == other.N && K == other.K;
  }
};

struct ProgramKeyHash {
  size_t operator()(const ProgramKey& key) const noexcept
  {
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&](const uint64_t value) {
      hash ^= value;
      hash *= 1099511628211ULL;
    };
    mix((uint64_t)key.M);
    mix((uint64_t)key.N);
    mix((uint64_t)key.K);
    return (size_t)hash;
  }
};

using ProgramCache = std::unordered_map<ProgramKey, std::unique_ptr<CompiledProgram>, ProgramKeyHash>;

struct CachedSurface {
  size_t width;
  size_t height;
  size_t alloc_bytes;
  CVPixelBufferRef pixel_buffer;
  IOSurfaceRef surface;
  mtl_buffer_t* buffer;
  uint64_t last_used;
};

struct SurfaceCache {
  std::vector<std::unique_ptr<CachedSurface>> entries;
  size_t total_alloc_bytes = 0;
  size_t limit_bytes = 0;
  uint64_t lru_clock = 0;
};

struct SharedScratch {
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;
  uint32_t weight_N = 0;
  uint32_t weight_K = 0;
  int weight_slot = -1;
  int output_slot = -1;
  int act_scale_slot = -1;
  size_t activation_surface_bytes = 0;
  size_t weight_surface_bytes = 0;
  size_t output_surface_bytes = 0;
  size_t activation_scale_bytes = 0;
  size_t activation_scale_capacity_bytes = 0;
  CVPixelBufferRef activation_pixel_buffer = nullptr;
  CVPixelBufferRef weight_pixel_buffer = nullptr;
  CVPixelBufferRef output_pixel_buffer = nullptr;
  IOSurfaceRef activation_surface = nullptr;
  IOSurfaceRef weight_surface = nullptr;
  IOSurfaceRef output_surface = nullptr;
  mtl_buffer_t* activation_surface_buffer = nullptr;
  mtl_buffer_t* weight_surface_buffer = nullptr;
  mtl_buffer_t* output_surface_buffer = nullptr;
  mtl_buffer_t* activation_scales = nullptr;
};

struct FastFence {
  mtl_buffer_t* timestamps = nullptr;
  id<MTLComputePipelineState> coherent_pipeline = nil;
  id<MTLComputePipelineState> update_pipeline = nil;
  uint32_t next_values[kFastFenceLaneCount] = {};
};

static void destroy_cached_surface(CachedSurface* const entry)
{
  if (!entry)
    return;
  if (entry->pixel_buffer)
    CFRelease(entry->pixel_buffer);
  if (entry->surface)
    CFRelease(entry->surface);
  if (entry->buffer)
    entry->buffer->release();
  entry->pixel_buffer = nullptr;
  entry->surface = nullptr;
  entry->buffer = nullptr;
}

static void destroy_surface_cache(SurfaceCache* const cache)
{
  if (!cache)
    return;
  for (auto& entry : cache->entries)
    destroy_cached_surface(entry.get());
  cache->entries.clear();
  cache->total_alloc_bytes = 0;
  cache->lru_clock = 0;
}

static void destroy_shared_scratch(SharedScratch* const scratch)
{
  if (!scratch)
    return;
  scratch->M = 0;
  scratch->N = 0;
  scratch->K = 0;
  scratch->weight_N = 0;
  scratch->weight_K = 0;
  scratch->weight_slot = -1;
  scratch->output_slot = -1;
  scratch->act_scale_slot = -1;
  scratch->activation_surface_bytes = 0;
  scratch->weight_surface_bytes = 0;
  scratch->output_surface_bytes = 0;
  scratch->activation_scale_bytes = 0;
  scratch->activation_scale_capacity_bytes = 0;
  scratch->activation_pixel_buffer = nullptr;
  scratch->weight_pixel_buffer = nullptr;
  scratch->output_pixel_buffer = nullptr;
  scratch->activation_surface = nullptr;
  scratch->weight_surface = nullptr;
  scratch->output_surface = nullptr;
  scratch->activation_surface_buffer = nullptr;
  scratch->weight_surface_buffer = nullptr;
  scratch->output_surface_buffer = nullptr;
  scratch->activation_scales = nullptr;
}

static void destroy_fast_fence(FastFence* const fence)
{
  if (!fence)
    return;
  if (fence->timestamps)
    fence->timestamps->release();
  if (fence->coherent_pipeline)
    [fence->coherent_pipeline release];
  if (fence->update_pipeline)
    [fence->update_pipeline release];
  fence->timestamps = nullptr;
  fence->coherent_pipeline = nil;
  fence->update_pipeline = nil;
  memset(fence->next_values, 0, sizeof(fence->next_values));
}

static std::atomic_uint* fast_fence_cpu_values(FastFence* const fence)
{
  return fence && fence->timestamps
      ? static_cast<std::atomic_uint*>(fence->timestamps->contents())
      : nullptr;
}

static NSString* fast_fence_source(void)
{
  return @"#pragma METAL internals : enable\n"
         @"#ifndef __METAL_MEMORY_SCOPE_SYSTEM__\n"
         @"#define __METAL_MEMORY_SCOPE_SYSTEM__ 3\n"
         @"#endif\n"
         @"#include <metal_stdlib>\n"
         @"#include <metal_atomic>\n"
         @"namespace metal {\n"
         @"constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);\n"
         @"}\n"
         @"using namespace metal;\n"
         @"[[kernel]] void ccv_ane_rowwise_input_coherent(\n"
         @"    volatile coherent(system) device uint* input [[buffer(0)]],\n"
         @"    uint index [[thread_position_in_grid]]) {\n"
         @"  input[index] = input[index];\n"
         @"  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_system);\n"
         @"}\n"
         @"[[kernel]] void ccv_ane_rowwise_fence_update(\n"
         @"    volatile coherent(system) device uint* timestamp [[buffer(0)]],\n"
         @"    constant uint& value [[buffer(1)]]) {\n"
         @"  timestamp[0] = value;\n"
         @"  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_system);\n"
         @"}\n";
}

static bool ensure_fast_fence(FastFence* const fence, mtl_device_t* const device, std::string* const error_out)
{
  if (!fence || !device) {
    if (error_out)
      *error_out = "fast fence cache is not available";
    return false;
  }
  if (fence->timestamps && fence->coherent_pipeline && fence->update_pipeline)
    return true;

  @autoreleasepool {
    id<MTLDevice> const metal_device = (__bridge id<MTLDevice>)(void*)device;
    if (!fence->timestamps) {
      id<MTLBuffer> const buffer = [metal_device newBufferWithLength:sizeof(uint32_t) * kFastFenceLaneCount
                                                             options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked)];
      if (!buffer) {
        if (error_out)
          *error_out = "failed to allocate fast fence timestamp buffer";
        return false;
      }
      fence->timestamps = (mtl_buffer_t*)(void*)buffer;
      std::atomic_uint* const values = fast_fence_cpu_values(fence);
      for (uint32_t i = 0; i < kFastFenceLaneCount; ++i)
        values[i].store(0, std::memory_order_relaxed);
    }

    if (!fence->coherent_pipeline || !fence->update_pipeline) {
      NSError* ns_error = nil;
      id<MTLLibrary> const library = [metal_device newLibraryWithSource:fast_fence_source()
                                                                options:nil
                                                                  error:&ns_error];
      if (!library) {
        if (error_out)
          *error_out = "failed to compile fast fence kernels: " + describe_nserror(ns_error);
        return false;
      }
      id<MTLFunction> const coherent_function = [library newFunctionWithName:@"ccv_ane_rowwise_input_coherent"];
      id<MTLFunction> const update_function = [library newFunctionWithName:@"ccv_ane_rowwise_fence_update"];
      if (!coherent_function || !update_function) {
        if (error_out)
          *error_out = "failed to create fast fence kernel functions";
        [coherent_function release];
        [update_function release];
        [library release];
        return false;
      }
      ns_error = nil;
      id<MTLComputePipelineState> const coherent_pipeline =
          [metal_device newComputePipelineStateWithFunction:coherent_function error:&ns_error];
      if (!coherent_pipeline) {
        if (error_out)
          *error_out = "failed to create fast fence coherent pipeline: " + describe_nserror(ns_error);
        [coherent_function release];
        [update_function release];
        [library release];
        return false;
      }
      ns_error = nil;
      id<MTLComputePipelineState> const update_pipeline =
          [metal_device newComputePipelineStateWithFunction:update_function error:&ns_error];
      if (!update_pipeline) {
        if (error_out)
          *error_out = "failed to create fast fence update pipeline: " + describe_nserror(ns_error);
        [coherent_pipeline release];
        [coherent_function release];
        [update_function release];
        [library release];
        return false;
      }
      if (fence->coherent_pipeline)
        [fence->coherent_pipeline release];
      if (fence->update_pipeline)
        [fence->update_pipeline release];
      fence->coherent_pipeline = coherent_pipeline;
      fence->update_pipeline = update_pipeline;
      [coherent_function release];
      [update_function release];
      [library release];
    }
  }
  if (error_out)
    error_out->clear();
  return true;
}

static void evict_surface_cache_entries(SurfaceCache* const cache, CachedSurface* const keep_entry, CVPixelBufferRef const exclude_pb = nullptr)
{
  while (cache->limit_bytes > 0 && cache->total_alloc_bytes > cache->limit_bytes) {
    auto victim_it = cache->entries.end();
    for (auto it = cache->entries.begin(); it != cache->entries.end(); ++it) {
      if (it->get() == keep_entry || (exclude_pb && (*it)->pixel_buffer == exclude_pb))
        continue;
      if (victim_it == cache->entries.end() || (*it)->last_used < (*victim_it)->last_used)
        victim_it = it;
    }
    if (victim_it == cache->entries.end())
      break;
    cache->total_alloc_bytes -= (*victim_it)->alloc_bytes;
    destroy_cached_surface(victim_it->get());
    cache->entries.erase(victim_it);
  }
}

static CachedSurface* find_or_create_cached_surface(
    SurfaceCache* const cache,
    mtl_device_t* const device,
    const size_t width,
    const size_t requested_height,
    const MLMultiArrayDataType dt,
    std::string* const error_out,
    CVPixelBufferRef const exclude_pb = nullptr)
{
  for (auto& entry : cache->entries)
    if (entry->width == width && entry->height == requested_height &&
        (!exclude_pb || entry->pixel_buffer != exclude_pb)) {
      entry->last_used = ++cache->lru_clock;
      return entry.get();
    }

  std::unique_ptr<CachedSurface> replacement(new CachedSurface {});
  replacement->width = width;
  replacement->height = requested_height;
  replacement->last_used = ++cache->lru_clock;
  replacement->pixel_buffer = create_pixel_buffer_for_dimensions(width, requested_height, dt, error_out);
  IOSurfaceRef const surface =
      replacement->pixel_buffer ? CVPixelBufferGetIOSurface(replacement->pixel_buffer) : nullptr;
  replacement->surface = surface ? (IOSurfaceRef)CFRetain(surface) : nullptr;
  replacement->alloc_bytes = replacement->surface ? IOSurfaceGetAllocSize(replacement->surface) : 0;
  replacement->buffer = create_surface_buffer(device, replacement->surface, replacement->alloc_bytes);
  if (!replacement->pixel_buffer || !replacement->surface || !replacement->buffer) {
    if (error_out && error_out->empty())
      *error_out = "failed to allocate cached CoreML rowwise surface";
    destroy_cached_surface(replacement.get());
    return nullptr;
  }

  cache->total_alloc_bytes += replacement->alloc_bytes;
  cache->entries.emplace_back(std::move(replacement));
  CachedSurface* const created = cache->entries.back().get();
  evict_surface_cache_entries(cache, created, exclude_pb);
  return created;
}

static NSString* mil_header()
{
  return @"program(1.3)\n"
         @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
         @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
         @"{\"coremltools-version\", \"9.0\"}})]\n"
         @"{\n";
}

static NSString* mil_fp16_literal(const float value)
{
  char buffer[64];
  snprintf(buffer, sizeof(buffer), "fp16(%a)", value);
  return [NSString stringWithUTF8String:buffer];
}

static NSString* shape_list_for_metadata(NSArray<NSNumber*>* const shape)
{
  NSMutableString* const s = [NSMutableString stringWithString:@"["];
  for (NSUInteger i = 0; i < shape.count; ++i)
    [s appendFormat:@"%@%@", shape[i], (i + 1 == shape.count) ? @"]" : @", "];
  return s;
}

static NSString* formatted_shape_from_tensor_shape(NSArray<NSNumber*>* const shape)
{
  NSMutableString* const s = [NSMutableString string];
  for (NSUInteger i = 0; i < shape.count; ++i) {
    [s appendFormat:@"%@", shape[i]];
    if (i + 1 != shape.count)
      [s appendString:@" x "];
  }
  return s;
}

static NSDictionary* schema_entry_for_name(NSString* const name, const char* const dtype, NSArray<NSNumber*>* const shape)
{
  return @{
    @"hasShapeFlexibility" : @"0",
    @"isOptional" : @"0",
    @"dataType" : [NSString stringWithUTF8String:dtype],
    @"shortDescription" : @"",
    @"shape" : shape_list_for_metadata(shape),
    @"formattedType" : [NSString stringWithFormat:@"MultiArray (%s %@)", dtype, formatted_shape_from_tensor_shape(shape)],
    @"name" : name,
    @"type" : @"MultiArray"
  };
}

static void append_uvarint(NSMutableData* const data, uint64_t value)
{
  do {
    uint8_t byte = (uint8_t)(value & 0x7f);
    value >>= 7;
    if (value)
      byte |= 0x80;
    [data appendBytes:&byte length:1];
  } while (value);
}

static void append_coremldata_feature_entry(
    NSMutableData* const payload,
    const uint8_t tag,
    NSString* const name,
    NSArray<NSNumber*>* const shape,
    const uint64_t dtype_code)
{
  NSData* const name_data = [name dataUsingEncoding:NSASCIIStringEncoding];
  NSMutableData* const dims = [NSMutableData data];
  for (NSNumber* dim in shape)
    append_uvarint(dims, dim.unsignedLongLongValue);

  NSMutableData* const nested = [NSMutableData data];
  const uint8_t dims_tag = 0x0a;
  const uint8_t dims_len = (uint8_t)dims.length;
  [nested appendBytes:&dims_tag length:1];
  [nested appendBytes:&dims_len length:1];
  [nested appendData:dims];
  const uint8_t dtype_tag = 0x10;
  [nested appendBytes:&dtype_tag length:1];
  append_uvarint(nested, dtype_code);

  NSMutableData* const inner = [NSMutableData data];
  const uint8_t inner_tag = 0x2a;
  const uint8_t inner_len = (uint8_t)nested.length;
  [inner appendBytes:&inner_tag length:1];
  [inner appendBytes:&inner_len length:1];
  [inner appendData:nested];

  NSMutableData* const body = [NSMutableData data];
  const uint8_t name_tag = 0x0a;
  const uint8_t name_len = (uint8_t)name_data.length;
  [body appendBytes:&name_tag length:1];
  [body appendBytes:&name_len length:1];
  [body appendData:name_data];
  const uint8_t shape_tag = 0x1a;
  const uint8_t shape_len = (uint8_t)inner.length;
  [body appendBytes:&shape_tag length:1];
  [body appendBytes:&shape_len length:1];
  [body appendData:inner];

  const uint8_t body_len = (uint8_t)body.length;
  [payload appendBytes:&tag length:1];
  [payload appendBytes:&body_len length:1];
  [payload appendData:body];
}

static NSString* generate_dynamic_i8_two_input_matmul_scaled_mil(
    const uint32_t K,
    const uint32_t N,
    const uint32_t padded_M,
    const float dq_scale,
    const uint32_t k_split)
{
  NSMutableString* const mil = [NSMutableString string];
  [mil appendString:mil_header()];
  [mil appendFormat:@"    func main<ios19>(tensor<int8, [1, 1, %u, %u]> w, tensor<int8, [1, 1, %u, %u]> x) {\n", N, K, K, padded_M];
  [mil appendFormat:@"        fp16 dq_scale = const()[name = string(\"dq_scale\"), val = %@];\n", mil_fp16_literal(dq_scale)];
  [mil appendString:@"        bool mm_transpose_x_0 = const()[name = string(\"mm_transpose_x_0\"), val = bool(false)];\n"];
  [mil appendString:@"        bool mm_transpose_y_0 = const()[name = string(\"mm_transpose_y_0\"), val = bool(false)];\n"];
  if (k_split == 1) {
    [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> xh = dequantize(input = x, scale = dq_scale)[name = string(\"xh\")];\n", K, padded_M];
    [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> wh = dequantize(input = w, scale = dq_scale)[name = string(\"wh\")];\n", N, K];
    [mil appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> mm = matmul(transpose_x = mm_transpose_x_0, transpose_y = mm_transpose_y_0, x = wh, y = xh)[name = string(\"mm\")];\n", N, padded_M];
  } else {
    const uint32_t split_K = K / k_split;
    [mil appendFormat:@"        tensor<int32, [4]> ws = const()[name = string(\"ws\"), val = tensor<int32, [4]>([1,1,%u,%u])];\n", N, split_K];
    [mil appendFormat:@"        tensor<int32, [4]> xs = const()[name = string(\"xs\"), val = tensor<int32, [4]>([1,1,%u,%u])];\n", split_K, padded_M];
    for (uint32_t i = 0; i < k_split; ++i) {
      [mil appendFormat:@"        tensor<int32, [4]> wb%u = const()[name = string(\"wb%u\"), val = tensor<int32, [4]>([0,0,0,%u])];\n", i, i, i * split_K];
      [mil appendFormat:@"        tensor<int32, [4]> xb%u = const()[name = string(\"xb%u\"), val = tensor<int32, [4]>([0,0,%u,0])];\n", i, i, i * split_K];
      [mil appendFormat:@"        tensor<int8, [1,1,%u,%u]> wq%u = slice_by_size(x = w, begin = wb%u, size = ws)[name = string(\"wq%u\")];\n", N, split_K, i, i, i];
      [mil appendFormat:@"        tensor<int8, [1,1,%u,%u]> xq%u = slice_by_size(x = x, begin = xb%u, size = xs)[name = string(\"xq%u\")];\n", split_K, padded_M, i, i, i];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> wh%u = dequantize(input = wq%u, scale = dq_scale)[name = string(\"wh%u\")];\n", N, split_K, i, i, i];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> xh%u = dequantize(input = xq%u, scale = dq_scale)[name = string(\"xh%u\")];\n", split_K, padded_M, i, i, i];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> mm%u = matmul(transpose_x = mm_transpose_x_0, transpose_y = mm_transpose_y_0, x = wh%u, y = xh%u)[name = string(\"mm%u\")];\n", N, padded_M, i, i, i, i];
    }
    std::vector<NSString*> terms;
    terms.reserve(k_split);
    for (uint32_t i = 0; i < k_split; ++i)
      terms.push_back([NSString stringWithFormat:@"mm%u", i]);
    uint32_t sum_idx = 0;
    while (terms.size() > 1) {
      std::vector<NSString*> next_terms;
      next_terms.reserve((terms.size() + 1) / 2);
      for (size_t i = 0; i < terms.size(); i += 2) {
        if (i + 1 < terms.size()) {
          const bool is_final = (terms.size() == 2);
          NSString* const out_name = is_final ? @"mm" : [NSString stringWithFormat:@"sum%u", sum_idx++];
          [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> %@ = add(x = %@, y = %@)[name = string(\"%@\")];\n", N, padded_M, out_name, terms[i], terms[i + 1], out_name];
          next_terms.push_back(out_name);
        } else {
          next_terms.push_back(terms[i]);
        }
      }
      terms = std::move(next_terms);
    }
  }
  [mil appendString:@"    } -> (mm);\n}\n"];
  return mil;
}

static NSString* build_manifest_json(const NSString* const model_path, const NSString* const weight_path)
{
  NSString* const model_id = [[NSUUID UUID] UUIDString];
  NSString* const weight_id = [[NSUUID UUID] UUIDString];
  NSDictionary* const manifest = @{
    @"fileFormatVersion": @"1.0.0",
    @"itemInfoEntries": @{
      model_id: @{
        @"author": @"com.apple.CoreML",
        @"description": @"CoreML Model Specification",
        @"name": [model_path.lastPathComponent stringByDeletingPathExtension],
        @"path": model_path,
      },
      weight_id: @{
        @"author": @"com.apple.CoreML",
        @"description": @"CoreML Model Weights",
        @"name": @"weights",
        @"path": weight_path,
      },
    },
    @"rootModelIdentifier": model_id,
  };
  NSData* const data = [NSJSONSerialization dataWithJSONObject:manifest options:NSJSONWritingPrettyPrinted error:nil];
  return [[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] autorelease];
}

static bool write_text_file(NSString* const text, NSString* const path, std::string* const error_out)
{
  NSData* const data = [text dataUsingEncoding:NSUTF8StringEncoding];
  if (data && [data writeToFile:path atomically:YES])
    return true;
  if (error_out)
    *error_out = "failed to write " + std::string(path.UTF8String);
  return false;
}

static NSMutableDictionary* default_metadata_root(void)
{
  return [[[NSMutableDictionary alloc] initWithDictionary:@{
    @"metadataOutputVersion" : @"3.0",
    @"outputSchema" : @[],
    @"modelParameters" : @[],
    @"specificationVersion" : @10,
    @"mlProgramOperationTypeHistogram" : @{ @"Ios19.dequantize" : @2, @"Ios18.matmul" : @1 },
    @"computePrecision" : @"Float16",
    @"isUpdatable" : @"0",
    @"stateSchema" : @[],
    @"availability" : @{
      @"macOS" : @"16.0",
      @"tvOS" : @"19.0",
      @"visionOS" : @"3.0",
      @"watchOS" : @"12.0",
      @"iOS" : @"19.0",
      @"macCatalyst" : @"19.0"
    },
    @"modelType" : @{ @"name" : @"MLModelType_mlProgram" },
    @"userDefinedMetadata" : @{
      @"com.github.apple.coremltools.version" : @"9.0",
      @"com.github.apple.coremltools.source" : @"milinternal",
      @"com.github.apple.coremltools.conversion_date" : @"2026-04-08"
    },
    @"inputSchema" : @[],
    @"generatedClassName" : @"w_a",
    @"method" : @"predict"
  }] autorelease];
}

static NSString* build_metadata_json(
    const uint32_t K,
    const uint32_t N,
    const uint32_t padded_M,
    const uint32_t n_split,
    const uint32_t k_split)
{
  NSMutableDictionary* const root = default_metadata_root();
  NSArray<NSNumber*>* const x_shape = make_shape(1, 1, K, padded_M);
  NSArray<NSNumber*>* const w_shape = make_shape(1, 1, N, K);
  NSArray<NSNumber*>* const y_shape = make_shape(1, 1, N, padded_M);
  root[@"inputSchema"] = @[
    schema_entry_for_name(@"x", "Int8", x_shape),
    schema_entry_for_name(@"w", "Int8", w_shape),
  ];
  root[@"outputSchema"] = @[
    schema_entry_for_name(@"mm", "Float16", y_shape),
  ];
  if (n_split > 1) {
    root[@"mlProgramOperationTypeHistogram"] = @{
      @"Ios19.dequantize" : @(k_split + n_split * k_split),
      @"Ios18.matmul" : @(n_split * k_split),
      @"Ios18.slice_by_size" : @((k_split > 1 ? k_split : 0) + n_split * k_split),
      @"Ios18.add" : @(n_split * (k_split > 0 ? k_split - 1 : 0)),
      @"Ios15.concat" : @1,
    };
  } else if (k_split > 1) {
    root[@"mlProgramOperationTypeHistogram"] = @{
      @"Ios19.dequantize" : @(k_split * 2),
      @"Ios18.matmul" : @(k_split),
      @"Ios18.slice_by_size" : @(k_split * 2),
      @"Ios18.add" : @(k_split - 1),
    };
  }
  NSData* const json_data = [NSJSONSerialization dataWithJSONObject:@[root] options:NSJSONWritingPrettyPrinted error:nil];
  return [[[NSString alloc] initWithData:json_data encoding:NSUTF8StringEncoding] autorelease];
}

static const uint8_t kManualCoreMLDataHeader[0x53] = {
  0xf6, 0x01, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x67, 0x65, 0x6e, 0x65, 0x72, 0x69, 0x63, 0x0a, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3d, 0x00, 0x00, 0x00
};

static const uint8_t kManualCoreMLDataTrailer[16] = {
  0xf6, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

static const uint8_t kCoreMLToolsCoreMLDataMetadataField[164] = {
  0xa2, 0x06, 0xa0, 0x01, 0xa2, 0x06, 0x3a, 0x0a, 0x2c, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74,
  0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c,
  0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x63, 0x6f, 0x6e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e,
  0x5f, 0x64, 0x61, 0x74, 0x65, 0x12, 0x0a, 0x32, 0x30, 0x32, 0x36, 0x2d, 0x30, 0x34, 0x2d, 0x30,
  0x38, 0xa2, 0x06, 0x32, 0x0a, 0x23, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74, 0x68, 0x75, 0x62,
  0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c, 0x74, 0x6f, 0x6f,
  0x6c, 0x73, 0x2e, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x12, 0x0b, 0x6d, 0x69, 0x6c, 0x69, 0x6e,
  0x74, 0x65, 0x72, 0x6e, 0x61, 0x6c, 0xa2, 0x06, 0x2b, 0x0a, 0x24, 0x63, 0x6f, 0x6d, 0x2e, 0x67,
  0x69, 0x74, 0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65,
  0x6d, 0x6c, 0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x12,
  0x03, 0x39, 0x2e, 0x30
};

static NSData* synthesized_coremldata(const uint32_t K, const uint32_t N, const uint32_t padded_M)
{
  NSMutableData* const payload = [NSMutableData data];
  append_coremldata_feature_entry(payload, 0x0a, @"x", make_shape(1, 1, K, padded_M), 0x20008);
  append_coremldata_feature_entry(payload, 0x0a, @"w", make_shape(1, 1, N, K), 0x20008);
  append_coremldata_feature_entry(payload, 0x52, @"mm", make_shape(1, 1, N, padded_M), 0x10010);
  [payload appendBytes:kCoreMLToolsCoreMLDataMetadataField length:sizeof(kCoreMLToolsCoreMLDataMetadataField)];

  NSMutableData* const out = [NSMutableData dataWithBytes:kManualCoreMLDataHeader length:sizeof(kManualCoreMLDataHeader)];
  const uint64_t payload_len = (uint64_t)payload.length;
  uint8_t payload_len_le[8];
  for (int i = 0; i < 8; ++i)
    payload_len_le[i] = (uint8_t)((payload_len >> (8 * i)) & 0xff);
  [out replaceBytesInRange:NSMakeRange(0x4b, 8) withBytes:payload_len_le];
  [out appendData:payload];
  [out appendBytes:kManualCoreMLDataTrailer length:sizeof(kManualCoreMLDataTrailer)];
  return out;
}

static void select_two_input_names(
    NSDictionary<NSString*, MLFeatureDescription*>* const features,
    NSString** const x_out,
    NSString** const w_out)
{
  NSString* x = @"x";
  NSString* w = @"w";
  if (features && features.count >= 2) {
    NSMutableArray<NSString*>* const keys = [NSMutableArray array];
    for (NSString* key in features) {
      MLFeatureDescription* const desc = features[key];
      if (desc.type == MLFeatureTypeMultiArray)
        [keys addObject:key];
    }
    if (keys.count >= 2) {
      x = [keys containsObject:@"x"] ? @"x" : keys[0];
      w = [keys containsObject:@"w"] ? @"w" : ([keys[0] isEqualToString:x] ? keys[1] : keys[0]);
    }
  }
  if (x_out)
    *x_out = x;
  if (w_out)
    *w_out = w;
}

static NSString* generate_tiled_i8_matmul_mil(
    const uint32_t K, const uint32_t N, const uint32_t M, const float dq_scale, const uint32_t n_split, const uint32_t k_split)
{
  if (n_split <= 1)
    return generate_dynamic_i8_two_input_matmul_scaled_mil(K, N, M, dq_scale, k_split);
  const uint32_t sn = N / n_split, sk = K / k_split;
  NSMutableString* const mil = [NSMutableString stringWithString:mil_header()];
  [mil appendFormat:@"    func main<ios19>(tensor<int8, [1, 1, %u, %u]> w, tensor<int8, [1, 1, %u, %u]> x) {\n", N, K, K, M];
  [mil appendFormat:@"        fp16 dq_s = const()[name = string(\"dq_s\"), val = %@];\n", mil_fp16_literal(dq_scale)];
  [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
  [mil appendString:@"        int32 cat_ax = const()[name = string(\"cat_ax\"), val = int32(2)];\n"];
  [mil appendFormat:@"        tensor<int32, [4]> ws = const()[name = string(\"ws\"), val = tensor<int32, [4]>([1,1,%u,%u])];\n", sn, sk];
  if (k_split > 1)
    [mil appendFormat:@"        tensor<int32, [4]> xs = const()[name = string(\"xs\"), val = tensor<int32, [4]>([1,1,%u,%u])];\n", sk, M];
  for (uint32_t ki = 0; ki < k_split; ++ki) {
    if (k_split == 1) {
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> xh0 = dequantize(input = x, scale = dq_s)[name = string(\"xh0\")];\n", K, M];
    } else {
      [mil appendFormat:@"        tensor<int32, [4]> xb%u = const()[name = string(\"xb%u\"), val = tensor<int32, [4]>([0,0,%u,0])];\n", ki, ki, ki * sk];
      [mil appendFormat:@"        tensor<int8, [1,1,%u,%u]> xq%u = slice_by_size(x = x, begin = xb%u, size = xs)[name = string(\"xq%u\")];\n", sk, M, ki, ki, ki];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> xh%u = dequantize(input = xq%u, scale = dq_s)[name = string(\"xh%u\")];\n", sk, M, ki, ki, ki];
    }
  }
  NSMutableArray<NSString*>* const n_outs = [NSMutableArray arrayWithCapacity:n_split];
  for (uint32_t ni = 0; ni < n_split; ++ni) {
    NSMutableArray<NSString*>* terms = [NSMutableArray arrayWithCapacity:k_split];
    for (uint32_t ki = 0; ki < k_split; ++ki) {
      [mil appendFormat:@"        tensor<int32, [4]> wb_%u_%u = const()[name = string(\"wb_%u_%u\"), val = tensor<int32, [4]>([0,0,%u,%u])];\n", ni, ki, ni, ki, ni * sn, ki * sk];
      [mil appendFormat:@"        tensor<int8, [1,1,%u,%u]> wq_%u_%u = slice_by_size(x = w, begin = wb_%u_%u, size = ws)[name = string(\"wq_%u_%u\")];\n", sn, sk, ni, ki, ni, ki, ni, ki];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> wh_%u_%u = dequantize(input = wq_%u_%u, scale = dq_s)[name = string(\"wh_%u_%u\")];\n", sn, sk, ni, ki, ni, ki, ni, ki];
      [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> t_%u_%u = matmul(transpose_x = fls, transpose_y = fls, x = wh_%u_%u, y = xh%u)[name = string(\"t_%u_%u\")];\n", sn, M, ni, ki, ni, ki, ki, ni, ki];
      [terms addObject:[NSString stringWithFormat:@"t_%u_%u", ni, ki]];
    }
    uint32_t si = 0;
    while (terms.count > 1) {
      NSMutableArray<NSString*>* const nxt = [NSMutableArray array];
      for (NSUInteger i = 0; i < terms.count; i += 2) {
        if (i + 1 < terms.count) {
          NSString* const on = [NSString stringWithFormat:@"a_%u_%u", ni, si++];
          [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> %@ = add(x = %@, y = %@)[name = string(\"%@\")];\n", sn, M, on, terms[i], terms[i + 1], on];
          [nxt addObject:on];
        } else {
          [nxt addObject:terms[i]];
        }
      }
      terms = nxt;
    }
    [n_outs addObject:terms[0]];
  }
  [mil appendFormat:@"        tensor<fp16, [1,1,%u,%u]> mm = concat(axis = cat_ax, interleave = fls, values = (%@))[name = string(\"mm\")];\n    } -> (mm);\n}\n", N, M, [n_outs componentsJoinedByString:@", "]];
  return mil;
}

static std::unique_ptr<CompiledProgram> compile_program(
    const uint32_t padded_M,
    const uint32_t N,
    const uint32_t K,
    std::string* const error_out)
{
  @autoreleasepool {
    const float model_scale = 1.0f / std::sqrt((float)K);
    uint32_t n_split = 1;
    uint32_t k_split = select_matmul_k_split(padded_M, N, K);
    if (padded_M > kANESmallM) {
      if (K == 6144 && N == 16384) { n_split = 16; k_split = 3; }
      else if (K == 16384 && N == 6144) { n_split = 4; k_split = 4; }
    }
    NSString* const temp_directory = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.mlmodelc", [[NSUUID UUID] UUIDString]]];
    NSFileManager* const file_manager = [NSFileManager defaultManager];
    NSError* error = nil;
    if (![file_manager createDirectoryAtPath:[temp_directory stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:&error]) {
      if (error_out)
        *error_out = "failed to create manual .mlmodelc: " + describe_nserror(error);
      return {};
    }
    NSData* const coremldata = synthesized_coremldata(K, N, padded_M);
    if (![coremldata writeToFile:[temp_directory stringByAppendingPathComponent:@"coremldata.bin"] atomically:YES]) {
      if (error_out)
        *error_out = "failed to write coremldata.bin";
      return {};
    }
    if (!write_text_file(generate_tiled_i8_matmul_mil(K, N, padded_M, model_scale, n_split, k_split),
                         [temp_directory stringByAppendingPathComponent:@"model.mil"], error_out))
      return {};
    if (!write_text_file(build_metadata_json(K, N, padded_M, n_split, k_split),
                         [temp_directory stringByAppendingPathComponent:@"metadata.json"], error_out))
      return {};
    if (!write_text_file(build_manifest_json(@"model.mil", @"weights"),
                         [temp_directory stringByAppendingPathComponent:@"Manifest.json"], error_out))
      return {};
    if (![[NSData data] writeToFile:[temp_directory stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES]) {
      if (error_out)
        *error_out = "failed to write empty weight.bin";
      return {};
    }
    MLModelConfiguration* const cfg = [[[MLModelConfiguration alloc] init] autorelease];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSURL* const model_dir_url = [NSURL fileURLWithPath:temp_directory];
    MLModel* const model = [MLModel modelWithContentsOfURL:model_dir_url configuration:cfg error:&error];
    if (!model) {
      if (error_out)
        *error_out = "modelWithContentsOfURL failed: " + describe_nserror(error);
      return {};
    }
    NSDictionary<NSString*, MLFeatureDescription*>* const in_desc = model.modelDescription.inputDescriptionsByName;
    NSDictionary<NSString*, MLFeatureDescription*>* const out_desc = model.modelDescription.outputDescriptionsByName;
    if (in_desc.count < 2 || out_desc.count < 1) {
      if (error_out)
        *error_out = "invalid model feature counts";
      return {};
    }
    NSString* x_name = @"x";
    NSString* w_name = @"w";
    select_two_input_names(in_desc, &x_name, &w_name);
    NSString* const y_name = out_desc.allKeys[0];
    MLFeatureDescription* const x_desc = in_desc[x_name];
    MLFeatureDescription* const w_desc = in_desc[w_name];
    MLFeatureDescription* const y_desc = out_desc[y_name];
    if (!x_desc.multiArrayConstraint || !w_desc.multiArrayConstraint || !y_desc.multiArrayConstraint) {
      if (error_out)
        *error_out = "missing multiarray constraints on loaded CoreML model";
      return {};
    }
    if (x_desc.multiArrayConstraint.dataType != MLMultiArrayDataTypeInt8 ||
        w_desc.multiArrayConstraint.dataType != MLMultiArrayDataTypeInt8 ||
        y_desc.multiArrayConstraint.dataType != MLMultiArrayDataTypeFloat16) {
      if (error_out)
        *error_out = "unexpected CoreML model I/O data types";
      return {};
    }
    if (![file_manager removeItemAtPath:temp_directory error:&error]) {
      if (error_out)
        *error_out = "failed to remove loaded manual .mlmodelc: " + describe_nserror(error);
      return {};
    }
    return std::unique_ptr<CompiledProgram>(new CompiledProgram {
      padded_M,
      N,
      K,
      CFBridgingRetain(model),
      CFBridgingRetain(x_name),
      CFBridgingRetain(w_name),
      CFBridgingRetain(y_name),
    });
  }
}

} // namespace

struct AttnState {
  uint32_t R = 0, Hq = 0, Hk = 0, D = 0;
  id<MTLComputePipelineState> scale_q = nil;
  MLModel* model = nil;
  CVPixelBufferRef q_px = nullptr, k_px = nullptr, v_px = nullptr, o_px = nullptr;
  mtl_buffer_t* q_buf = nullptr; mtl_buffer_t* k_buf = nullptr;
  mtl_buffer_t* v_buf = nullptr; mtl_buffer_t* o_buf = nullptr;

  void reset_buffers() {
    if (q_buf) { q_buf->release(); q_buf = nullptr; }
    if (k_buf) { k_buf->release(); k_buf = nullptr; }
    if (v_buf) { v_buf->release(); v_buf = nullptr; }
    if (o_buf) { o_buf->release(); o_buf = nullptr; }
    if (q_px) { CFRelease(q_px); q_px = nullptr; }
    if (k_px) { CFRelease(k_px); k_px = nullptr; }
    if (v_px) { CFRelease(v_px); v_px = nullptr; }
    if (o_px) { CFRelease(o_px); o_px = nullptr; }
    if (model) { [model release]; model = nil; }
    R = Hq = Hk = D = 0;
  }
  ~AttnState() {
    reset_buffers();
    if (scale_q) { [scale_q release]; scale_q = nil; }
  }
};

struct AttnPackParams { uint32_t count4; float scale; };

static NSString* attn_pack_metal_source(void)
{
  return @"#include <metal_stdlib>\n"
         @"using namespace metal;\n"
         @"struct P { uint count4; float scale; };\n"
         @"kernel void scale_q(device const half4* src [[buffer(0)]], device half4* dst [[buffer(1)]], constant P& p [[buffer(2)]], uint idx [[thread_position_in_grid]]) {\n"
         @"  if (idx < p.count4) dst[idx] = half4(float4(src[idx]) * p.scale);\n"
         @"}\n";
}

struct ccv_nnc_mfa_ane_rowwise_coreml_cache_s {
  mtl_device_t* device = nullptr;
  ProgramCache program_cache;
  SharedScratch scratch;
  FastFence fast_fence;
  SurfaceCache activation_surface_cache;
  SurfaceCache weight_surface_cache;
  CachedSurface* preblit_surface = nullptr;
  SurfaceCache output_surface_cache[2];
  int active_out_slot = 0;
  int active_act_scale_slot = 0;
  mtl_buffer_t* activation_scales_slots[2] = { nullptr, nullptr };
  size_t activation_scale_caps[2] = { 0, 0 };
  id<MTLCommandBuffer> deq_cbs[2] = { nil, nil };
  int active_weight_slot = 0;
  std::mutex preblit_mutex;
  std::condition_variable preblit_cv;
  dispatch_queue_t preblit_cpu_queue = nullptr;
  id<MTLCommandQueue> preblit_mtl_queue = nil;
  bool preblit_inflight = false;
  bool preblit_ready = false;
  int preblit_fd = -1;
  off_t preblit_file_offset = 0;
  uint32_t preblit_N = 0;
  uint32_t preblit_K = 0;
  int preblit_slot = 1;
  std::atomic<uint64_t> pb_wait_ns{0}, pb_map_ns{0}, pb_surf_ns{0}, pb_blit_ns{0};
  size_t preblit_scale_offset = 0;
  size_t preblit_scale_bytes = 0;
  int active_scale_slot = 0;
  int prev_scale_slot = 2;
  int prev2_scale_slot = 3;
  int preblit_scale_slot = 1;
  id<MTLBuffer> weight_scales_buffers[4] = { nil, nil, nil, nil };
  size_t weight_scales_caps[4] = { 0, 0, 0, 0 };
  std::atomic<uint64_t> ane_attn_ns{0};
  AttnState attn;
};

struct ccv_nnc_mfa_ane_rowwise_coreml_program_s {
  CompiledProgram* program;
};

extern "C" void ccv_nnc_mfa_log_message(const char* message);

extern "C" void ccv_nnc_mfa_log_message(const char* message);
static void log_attn_err(const char* tag, const std::string& msg) {
  static std::mutex m; static bool logged = false;
  std::lock_guard<std::mutex> lk(m);
  if (!logged) { logged = true; std::string s = std::string("ANE-ATTN-ERR ") + tag + ": " + msg; ccv_nnc_mfa_log_message(s.c_str()); }
}

static bool ensure_attn_state(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* const cache,
    const uint32_t R, const uint32_t Hq, const uint32_t Hk, const uint32_t D)
{
  if (!cache || !cache->device || Hk == 0 || Hk > 12 || (Hq % Hk) != 0 || D != 128)
    return false;
  AttnState& a = cache->attn;
  id<MTLDevice> const dev = (__bridge id<MTLDevice>)(void*)cache->device;
  if (!a.scale_q) {
    @autoreleasepool {
      NSError* err = nil;
      id<MTLLibrary> const lib = [dev newLibraryWithSource:attn_pack_metal_source() options:nil error:&err];
      if (!lib) { log_attn_err("metal_lib", describe_nserror(err)); return false; }
      id<MTLFunction> const fsq = [lib newFunctionWithName:@"scale_q"];
      if (fsq) a.scale_q = [dev newComputePipelineStateWithFunction:fsq error:&err];
      [fsq release]; [lib release];
      if (!a.scale_q) { log_attn_err("metal_pso", describe_nserror(err)); return false; }
    }
  }
  if (a.model && a.R == R && a.Hq == Hq && a.Hk == Hk && a.D == D && a.q_buf && a.k_buf && a.v_buf && a.o_buf)
    return true;
  a.reset_buffers();
  @autoreleasepool {
    const uint32_t ratio = Hq / Hk, wq = Hq * D, wkv = Hk * D;
    NSString* const hdr = mil_header();
    NSMutableString* const mil = [NSMutableString stringWithFormat:
      @"%@    func main<ios19>(tensor<fp16, [1, 1, %u, %u]> q, tensor<fp16, [1, 1, %u, %u]> k, tensor<fp16, [1, 1, %u, %u]> v) {\n"
      @"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"
      @"        int32 cax1 = const()[name = string(\"cax1\"), val = int32(1)];\n"
      @"        int32 cax2 = const()[name = string(\"cax2\"), val = int32(2)];\n"
      @"        int32 sax = const()[name = string(\"sax\"), val = int32(3)];\n"
      @"        tensor<int32, [4]> pq = const()[name = string(\"pq\"), val = tensor<int32, [4]>([0,2,1,3])];\n"
      @"        tensor<int32, [4]> pk = const()[name = string(\"pk\"), val = tensor<int32, [4]>([0,2,3,1])];\n"
      @"        tensor<int32, [4]> srq4 = const()[name = string(\"srq4\"), val = tensor<int32, [4]>([1,%u,%u,128])];\n"
      @"        tensor<int32, [4]> srkv4 = const()[name = string(\"srkv4\"), val = tensor<int32, [4]>([1,%u,%u,128])];\n"
      @"        tensor<int32, [4]> sr1 = const()[name = string(\"sr1\"), val = tensor<int32, [4]>([1,1,%u,%u])];\n"
      @"        tensor<int32, [4]> szf = const()[name = string(\"szf\"), val = tensor<int32, [4]>([1,%u,128,128])];\n"
      @"        tensor<int32, [4]> kzs = const()[name = string(\"kzs\"), val = tensor<int32, [4]>([1,1,128,%u])];\n"
      @"        tensor<int32, [4]> vzs = const()[name = string(\"vzs\"), val = tensor<int32, [4]>([1,1,%u,128])];\n"
      @"        tensor<fp16, [1,%u,%u,128]> qr = reshape(shape = srq4, x = q)[name = string(\"qr\")];\n"
      @"        tensor<fp16, [1,%u,%u,128]> qt = transpose(perm = pq, x = qr)[name = string(\"qt\")];\n"
      @"        tensor<fp16, [1,%u,%u,128]> kr = reshape(shape = srkv4, x = k)[name = string(\"kr\")];\n"
      @"        tensor<fp16, [1,%u,128,%u]> kt = transpose(perm = pk, x = kr)[name = string(\"kt\")];\n"
      @"        tensor<fp16, [1,%u,%u,128]> vr = reshape(shape = srkv4, x = v)[name = string(\"vr\")];\n"
      @"        tensor<fp16, [1,%u,%u,128]> vt = transpose(perm = pq, x = vr)[name = string(\"vt\")];\n",
      hdr, R, wq, R, wkv, R, wkv, R, Hq, R, Hk, R, wq, ratio, R, R, R, Hq, Hq, R, R, Hk, Hk, R, R, Hk, Hk, R];
    NSMutableArray* const g_outs = [NSMutableArray array];
    uint32_t total_slices = 0;
    for (uint32_t g = 0; g < Hk; ++g) {
      NSString* kg = @"kt"; NSString* vg = @"vt";
      if (Hk > 1) {
        kg = [NSString stringWithFormat:@"kg%u", g]; vg = [NSString stringWithFormat:@"vg%u", g];
        [mil appendFormat:@"        tensor<int32, [4]> kb%u = const()[name = string(\"kb%u\"), val = tensor<int32, [4]>([0,%u,0,0])];\n        tensor<fp16, [1,1,128,%u]> %@ = slice_by_size(x = kt, begin = kb%u, size = kzs)[name = string(\"%@\")];\n        tensor<fp16, [1,1,%u,128]> %@ = slice_by_size(x = vt, begin = kb%u, size = vzs)[name = string(\"%@\")];\n", g, g, g, R, kg, g, kg, R, vg, g, vg];
      }
      NSMutableArray* const outs = [NSMutableArray array];
      int idx = 0;
      for (uint32_t off = 0; off < R; off += 128, ++idx, ++total_slices) {
        const uint32_t cur = std::min(128u, R - off);
        if (g == 0 && cur < 128)
          [mil appendFormat:@"        tensor<int32, [4]> szt = const()[name = string(\"szt\"), val = tensor<int32, [4]>([1,%u,%u,128])];\n", ratio, cur];
        NSString* const szn = (cur == 128) ? @"szf" : @"szt";
        [mil appendFormat:@"        tensor<int32, [4]> b_%u_%d = const()[name = string(\"b_%u_%d\"), val = tensor<int32, [4]>([0,%u,%u,0])];\n        tensor<fp16, [1,%u,%u,128]> q_%u_%d = slice_by_size(x = qt, begin = b_%u_%d, size = %@)[name = string(\"q_%u_%d\")];\n        tensor<fp16, [1,%u,%u,%u]> s_%u_%d = matmul(transpose_x = fls, transpose_y = fls, x = q_%u_%d, y = %@)[name = string(\"s_%u_%d\")];\n        tensor<fp16, [1,%u,%u,%u]> p_%u_%d = softmax(axis = sax, x = s_%u_%d)[name = string(\"p_%u_%d\")];\n        tensor<fp16, [1,%u,%u,128]> o_%u_%d = matmul(transpose_x = fls, transpose_y = fls, x = p_%u_%d, y = %@)[name = string(\"o_%u_%d\")];\n", g, idx, g, idx, g * ratio, off, ratio, cur, g, idx, g, idx, szn, g, idx, ratio, cur, R, g, idx, g, idx, kg, g, idx, ratio, cur, R, g, idx, g, idx, g, idx, ratio, cur, g, idx, g, idx, vg, g, idx];
        [outs addObject:[NSString stringWithFormat:@"o_%u_%d", g, idx]];
      }
      NSString* const ogn = [NSString stringWithFormat:@"og%u", g];
      [mil appendFormat:@"        tensor<fp16, [1,%u,%u,128]> %@ = concat(axis = cax2, interleave = fls, values = (%@))[name = string(\"%@\")];\n", ratio, R, ogn, [outs componentsJoinedByString:@", "], ogn];
      [g_outs addObject:ogn];
    }
    NSString* oc_name = g_outs[0];
    if (Hk > 1) {
      oc_name = @"oc";
      [mil appendFormat:@"        tensor<fp16, [1,%u,%u,128]> oc = concat(axis = cax1, interleave = fls, values = (%@))[name = string(\"oc\")];\n", Hq, R, [g_outs componentsJoinedByString:@", "]];
    }
    [mil appendFormat:@"        tensor<fp16, [1,%u,%u,128]> ot = transpose(perm = pq, x = %@)[name = string(\"ot\")];\n        tensor<fp16, [1,1,%u,%u]> mm = reshape(shape = sr1, x = ot)[name = string(\"mm\")];\n    } -> (mm);\n}\n", R, Hq, oc_name, R, wq];
    NSString* const dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"%@.mlmodelc", [[NSUUID UUID] UUIDString]]];
    NSFileManager* const fm = [NSFileManager defaultManager];
    std::string err;
    NSArray<NSNumber*>* const qshp = make_shape(1, 1, R, wq);
    NSArray<NSNumber*>* const kvshp = make_shape(1, 1, R, wkv);
    NSMutableData* const pl = [NSMutableData data];
    append_coremldata_feature_entry(pl, 0x0a, @"q", qshp, 0x10010);
    append_coremldata_feature_entry(pl, 0x0a, @"k", kvshp, 0x10010);
    append_coremldata_feature_entry(pl, 0x0a, @"v", kvshp, 0x10010);
    append_coremldata_feature_entry(pl, 0x52, @"mm", qshp, 0x10010);
    [pl appendBytes:kCoreMLToolsCoreMLDataMetadataField length:sizeof(kCoreMLToolsCoreMLDataMetadataField)];
    NSMutableData* const cd = [NSMutableData dataWithBytes:kManualCoreMLDataHeader length:sizeof(kManualCoreMLDataHeader)];
    const uint64_t plen = (uint64_t)pl.length;
    uint8_t ple[8];
    for (int i = 0; i < 8; ++i) ple[i] = (uint8_t)((plen >> (8 * i)) & 0xff);
    [cd replaceBytesInRange:NSMakeRange(0x4b, 8) withBytes:ple];
    [cd appendData:pl];
    [cd appendBytes:kManualCoreMLDataTrailer length:sizeof(kManualCoreMLDataTrailer)];
    NSMutableDictionary* const root = default_metadata_root();
    root[@"inputSchema"] = @[schema_entry_for_name(@"q", "Float16", qshp), schema_entry_for_name(@"k", "Float16", kvshp), schema_entry_for_name(@"v", "Float16", kvshp)];
    root[@"outputSchema"] = @[schema_entry_for_name(@"mm", "Float16", qshp)];
    root[@"mlProgramOperationTypeHistogram"] = @{@"Ios18.matmul":@(total_slices * 2), @"Ios15.softmax":@(total_slices)};
    NSData* const jd = [NSJSONSerialization dataWithJSONObject:@[root] options:NSJSONWritingPrettyPrinted error:nil];
    NSString* const md = [[[NSString alloc] initWithData:jd encoding:NSUTF8StringEncoding] autorelease];
    if (![fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil] ||
        ![cd writeToFile:[dir stringByAppendingPathComponent:@"coremldata.bin"] atomically:YES] ||
        !write_text_file(mil, [dir stringByAppendingPathComponent:@"model.mil"], &err) ||
        !write_text_file(md, [dir stringByAppendingPathComponent:@"metadata.json"], &err) ||
        !write_text_file(build_manifest_json(@"model.mil", @"weights"), [dir stringByAppendingPathComponent:@"Manifest.json"], &err) ||
        ![[NSData data] writeToFile:[dir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES]) {
      [fm removeItemAtPath:dir error:nil]; log_attn_err("write_files", err); return false;
    }
    MLModelConfiguration* const cfg = [[[MLModelConfiguration alloc] init] autorelease];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError* ns_err = nil;
    MLModel* const mdl = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:dir] configuration:cfg error:&ns_err];
    [fm removeItemAtPath:dir error:nil];
    if (!mdl) { log_attn_err("mlmodel", describe_nserror(ns_err)); return false; }
    a.model = [mdl retain];
    a.R = R; a.Hq = Hq; a.Hk = Hk; a.D = D;
    a.q_px = create_pixel_buffer_for_dimensions(wq, R, MLMultiArrayDataTypeFloat16, &err);
    a.k_px = create_pixel_buffer_for_dimensions(wkv, R, MLMultiArrayDataTypeFloat16, &err);
    a.v_px = create_pixel_buffer_for_dimensions(wkv, R, MLMultiArrayDataTypeFloat16, &err);
    a.o_px = create_pixel_buffer_for_dimensions(wq, R, MLMultiArrayDataTypeFloat16, &err);
    auto mk_buf = [&](CVPixelBufferRef px) -> mtl_buffer_t* {
      IOSurfaceRef sf = px ? CVPixelBufferGetIOSurface(px) : nullptr;
      return sf ? create_surface_buffer(cache->device, sf, IOSurfaceGetAllocSize(sf)) : nullptr;
    };
    a.q_buf = mk_buf(a.q_px); a.k_buf = mk_buf(a.k_px); a.v_buf = mk_buf(a.v_px); a.o_buf = mk_buf(a.o_px);
    if (!a.q_buf || !a.k_buf || !a.v_buf || !a.o_buf) {
      log_attn_err("px_buf", err); a.reset_buffers(); return false;
    }
  }
  return true;
}

extern "C" {

ccv_nnc_mfa_ane_rowwise_coreml_cache_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_create(mtl_device_t* device)
{
  auto* const cache = new ccv_nnc_mfa_ane_rowwise_coreml_cache_t();
  cache->device = device;
  cache->activation_surface_cache.limit_bytes = kANEActivationSurfaceCacheLimitBytes;
  cache->weight_surface_cache.limit_bytes = kANEWeightSurfaceCacheLimitBytes;
  cache->output_surface_cache[0].limit_bytes = kANEOutputSurfaceCacheLimitBytes;
  cache->output_surface_cache[1].limit_bytes = kANEOutputSurfaceCacheLimitBytes;
  dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
  cache->preblit_cpu_queue = dispatch_queue_create("com.ccv.ane.preblit", attr);
  cache->preblit_mtl_queue = [(__bridge id<MTLDevice>)(void*)device newCommandQueue];
  return cache;
}

void ccv_nnc_mfa_ane_rowwise_coreml_cache_destroy(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  if (!cache)
    return;
  {
    std::unique_lock<std::mutex> lk(cache->preblit_mutex);
    cache->preblit_cv.wait(lk, [&]() { return !cache->preblit_inflight; });
  }
  if (cache->preblit_cpu_queue) {
    dispatch_release(cache->preblit_cpu_queue);
    cache->preblit_cpu_queue = nullptr;
  }
  if (cache->preblit_mtl_queue) {
    [cache->preblit_mtl_queue release];
    cache->preblit_mtl_queue = nil;
  }
  for (int i = 0; i < 2; ++i) {
    if (cache->deq_cbs[i]) { [cache->deq_cbs[i] release]; cache->deq_cbs[i] = nil; }
    if (cache->activation_scales_slots[i]) { cache->activation_scales_slots[i]->release(); cache->activation_scales_slots[i] = nullptr; cache->activation_scale_caps[i] = 0; }
  }
  for (int i = 0; i < 4; ++i) {
    if (cache->weight_scales_buffers[i]) {
      [cache->weight_scales_buffers[i] release];
      cache->weight_scales_buffers[i] = nil;
      cache->weight_scales_caps[i] = 0;
    }
  }
  cache->program_cache.clear();
  destroy_shared_scratch(&cache->scratch);
  destroy_fast_fence(&cache->fast_fence);
  destroy_surface_cache(&cache->activation_surface_cache);
  destroy_surface_cache(&cache->weight_surface_cache);
  destroy_surface_cache(&cache->output_surface_cache[0]);
  destroy_surface_cache(&cache->output_surface_cache[1]);
  delete cache;
}

int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t padded_M,
    uint32_t N,
    uint32_t K,
    char* error_out,
    size_t error_out_size)
{
  std::string error;
  if (!cache || !cache->device) {
    set_error(error_out, error_out_size, "ANE rowwise cache is not initialized");
    return 0;
  }
  const size_t activation_surface_bytes = (size_t)K * padded_M * sizeof(int8_t);
  const size_t weight_surface_bytes = (size_t)N * K * sizeof(int8_t);
  const size_t output_surface_bytes = (size_t)N * padded_M * sizeof(uint16_t);
  // Reserve the widest scale type so FP16, BF16, and FP32 transforms can share the shape cache.
  const size_t activation_scale_bytes = (size_t)padded_M * sizeof(float);
  SharedScratch& scratch = cache->scratch;
  const int os = cache->active_out_slot, as = cache->active_act_scale_slot;
  const bool io_ok = (scratch.M == padded_M && scratch.N == N && scratch.K == K && scratch.output_slot == os && scratch.act_scale_slot == as && scratch.activation_surface && scratch.output_surface && scratch.activation_surface_buffer && scratch.output_surface_buffer && cache->activation_scales_slots[as] && cache->activation_scale_caps[as] >= activation_scale_bytes);
  const bool w_ok = (scratch.weight_N == N && scratch.weight_K == K && scratch.weight_slot == cache->active_weight_slot && scratch.weight_surface && scratch.weight_pixel_buffer && scratch.weight_surface_buffer);
  const bool scratch_shape_matches = (io_ok && w_ok);
  if (scratch_shape_matches &&
      scratch.activation_surface && scratch.weight_surface && scratch.output_surface &&
      scratch.activation_surface_buffer && scratch.weight_surface_buffer &&
      scratch.output_surface_buffer && scratch.activation_scales &&
      scratch.activation_scale_capacity_bytes >= activation_scale_bytes) {
    set_error(error_out, error_out_size, "");
    return 1;
  }
  if (!io_ok) {
    CachedSurface* const a_e = find_or_create_cached_surface(&cache->activation_surface_cache, cache->device, padded_M, K, MLMultiArrayDataTypeInt8, &error);
    CachedSurface* const o_e = find_or_create_cached_surface(&cache->output_surface_cache[os], cache->device, padded_M, N, MLMultiArrayDataTypeFloat16, &error);
    scratch.output_slot = os;
    scratch.activation_surface = a_e ? a_e->surface : nullptr; scratch.output_surface = o_e ? o_e->surface : nullptr;
    scratch.activation_pixel_buffer = a_e ? a_e->pixel_buffer : nullptr; scratch.output_pixel_buffer = o_e ? o_e->pixel_buffer : nullptr;
    scratch.activation_surface_buffer = a_e ? a_e->buffer : nullptr; scratch.output_surface_buffer = o_e ? o_e->buffer : nullptr;
  }
  if (!w_ok) {
    CachedSurface* const w_e = find_or_create_cached_surface(&cache->weight_surface_cache, cache->device, K, N, MLMultiArrayDataTypeInt8, &error);
    scratch.weight_surface = w_e ? w_e->surface : nullptr; scratch.weight_pixel_buffer = w_e ? w_e->pixel_buffer : nullptr;
    scratch.weight_surface_buffer = w_e ? w_e->buffer : nullptr;
    scratch.weight_N = N; scratch.weight_K = K; scratch.weight_slot = cache->active_weight_slot;
  }
  if (!cache->activation_scales_slots[as] || cache->activation_scale_caps[as] < activation_scale_bytes) {
    if (cache->activation_scales_slots[as]) { cache->activation_scales_slots[as]->release(); cache->activation_scales_slots[as] = nullptr; }
    const size_t aligned_as = align_up(activation_scale_bytes, kANEScratchBufferAlignment);
    cache->activation_scales_slots[as] = cache->device->newBuffer(aligned_as, kSharedResourceOptions);
    cache->activation_scale_caps[as] = cache->activation_scales_slots[as] ? aligned_as : 0;
  }
  scratch.activation_scales = cache->activation_scales_slots[as];
  scratch.activation_scale_capacity_bytes = cache->activation_scale_caps[as];
  scratch.act_scale_slot = as;
  scratch.M = padded_M;
  scratch.N = N;
  scratch.K = K;
  scratch.activation_surface_bytes = activation_surface_bytes;
  scratch.weight_surface_bytes = weight_surface_bytes;
  scratch.output_surface_bytes = output_surface_bytes;
  scratch.activation_scale_bytes = activation_scale_bytes;
  if (!scratch.activation_surface || !scratch.weight_surface || !scratch.output_surface ||
      !scratch.activation_surface_buffer || !scratch.weight_surface_buffer ||
      !scratch.output_surface_buffer || !scratch.activation_scales) {
    if (error.empty())
      error = "failed to allocate CoreML rowwise scratch";
    destroy_surface_cache(&cache->activation_surface_cache);
    destroy_surface_cache(&cache->weight_surface_cache);
    destroy_surface_cache(&cache->output_surface_cache[0]);
    destroy_surface_cache(&cache->output_surface_cache[1]);
    destroy_shared_scratch(&scratch);
    set_error(error_out, error_out_size, error);
    return 0;
  }
  set_error(error_out, error_out_size, "");
  return 1;
}

int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_io_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, uint32_t padded_M, uint32_t N, uint32_t K, char* error_out, size_t error_out_size) {
  std::string error;
  if (!cache || !cache->device) { set_error(error_out, error_out_size, "ANE rowwise cache is not initialized"); return 0; }
  const size_t activation_surface_bytes = (size_t)K * padded_M * sizeof(int8_t);
  const size_t output_surface_bytes = (size_t)N * padded_M * sizeof(uint16_t);
  const size_t activation_scale_bytes = (size_t)padded_M * sizeof(float);
  SharedScratch& scratch = cache->scratch;
  const int os = cache->active_out_slot, as = cache->active_act_scale_slot;
  const bool a_ok = (scratch.M == padded_M && scratch.K == K && scratch.activation_surface && scratch.activation_pixel_buffer && scratch.activation_surface_buffer);
  const bool s_ok = (scratch.act_scale_slot == as && cache->activation_scales_slots[as] && cache->activation_scale_caps[as] >= activation_scale_bytes);
  const bool o_ok = (scratch.output_slot == os && scratch.M == padded_M && scratch.N == N && scratch.output_surface && scratch.output_pixel_buffer && scratch.output_surface_buffer);
  if (a_ok && s_ok && o_ok) {
    scratch.activation_scales = cache->activation_scales_slots[as]; scratch.activation_scale_capacity_bytes = cache->activation_scale_caps[as];
    scratch.activation_surface_bytes = activation_surface_bytes; scratch.output_surface_bytes = output_surface_bytes; scratch.activation_scale_bytes = activation_scale_bytes;
    set_error(error_out, error_out_size, ""); return 1;
  }
  if (!a_ok) {
    CachedSurface* const a_e = find_or_create_cached_surface(&cache->activation_surface_cache, cache->device, padded_M, K, MLMultiArrayDataTypeInt8, &error);
    scratch.activation_surface = a_e ? a_e->surface : nullptr; scratch.activation_pixel_buffer = a_e ? a_e->pixel_buffer : nullptr; scratch.activation_surface_buffer = a_e ? a_e->buffer : nullptr;
  }
  if (!o_ok) {
    CachedSurface* const o_e = find_or_create_cached_surface(&cache->output_surface_cache[os], cache->device, padded_M, N, MLMultiArrayDataTypeFloat16, &error);
    scratch.output_surface = o_e ? o_e->surface : nullptr; scratch.output_pixel_buffer = o_e ? o_e->pixel_buffer : nullptr; scratch.output_surface_buffer = o_e ? o_e->buffer : nullptr;
    scratch.output_slot = os;
  }
  if (!s_ok) {
    if (!cache->activation_scales_slots[as] || cache->activation_scale_caps[as] < activation_scale_bytes) {
      if (cache->activation_scales_slots[as]) { cache->activation_scales_slots[as]->release(); cache->activation_scales_slots[as] = nullptr; }
      const size_t aligned = align_up(activation_scale_bytes, kANEScratchBufferAlignment);
      cache->activation_scales_slots[as] = cache->device->newBuffer(aligned, kSharedResourceOptions);
      cache->activation_scale_caps[as] = cache->activation_scales_slots[as] ? aligned : 0;
    }
    scratch.act_scale_slot = as;
  }
  scratch.activation_scales = cache->activation_scales_slots[as]; scratch.activation_scale_capacity_bytes = cache->activation_scale_caps[as];
  scratch.M = padded_M; scratch.N = N; scratch.K = K;
  scratch.activation_surface_bytes = activation_surface_bytes; scratch.output_surface_bytes = output_surface_bytes; scratch.activation_scale_bytes = activation_scale_bytes;
  if (!scratch.activation_surface || !scratch.output_surface || !scratch.activation_surface_buffer || !scratch.output_surface_buffer || !scratch.activation_scales) {
    if (error.empty()) error = "failed to allocate CoreML rowwise io scratch";
    destroy_surface_cache(&cache->activation_surface_cache); destroy_surface_cache(&cache->weight_surface_cache); destroy_surface_cache(&cache->output_surface_cache[0]); destroy_surface_cache(&cache->output_surface_cache[1]); destroy_shared_scratch(&scratch);
    set_error(error_out, error_out_size, error); return 0;
  }
  set_error(error_out, error_out_size, ""); return 1;
}

int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_weight_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, uint32_t N, uint32_t K, char* error_out, size_t error_out_size) {
  std::string error;
  if (!cache || !cache->device) { set_error(error_out, error_out_size, "ANE rowwise cache is not initialized"); return 0; }
  SharedScratch& scratch = cache->scratch;
  if (scratch.weight_N == N && scratch.weight_K == K && scratch.weight_slot == cache->active_weight_slot && scratch.weight_surface && scratch.weight_pixel_buffer && scratch.weight_surface_buffer) { set_error(error_out, error_out_size, ""); return 1; }
  CachedSurface* const w_e = find_or_create_cached_surface(&cache->weight_surface_cache, cache->device, K, N, MLMultiArrayDataTypeInt8, &error);
  scratch.weight_surface = w_e ? w_e->surface : nullptr; scratch.weight_pixel_buffer = w_e ? w_e->pixel_buffer : nullptr; scratch.weight_surface_buffer = w_e ? w_e->buffer : nullptr;
  scratch.weight_N = N; scratch.weight_K = K; scratch.weight_slot = cache->active_weight_slot; scratch.weight_surface_bytes = (size_t)N * K * sizeof(int8_t);
  if (!scratch.weight_surface || !scratch.weight_pixel_buffer || !scratch.weight_surface_buffer) {
    if (error.empty()) error = "failed to allocate CoreML rowwise weight scratch";
    destroy_surface_cache(&cache->activation_surface_cache); destroy_surface_cache(&cache->weight_surface_cache); destroy_surface_cache(&cache->output_surface_cache[0]); destroy_surface_cache(&cache->output_surface_cache[1]); destroy_shared_scratch(&scratch);
    set_error(error_out, error_out_size, error); return 0;
  }
  set_error(error_out, error_out_size, ""); return 1;
}

mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_activation_surface_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  return cache ? cache->scratch.activation_surface_buffer : nullptr;
}

mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_output_surface_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  return cache ? cache->scratch.output_surface_buffer : nullptr;
}

mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_activation_scales_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  return cache ? cache->scratch.activation_scales : nullptr;
}

ccv_nnc_mfa_ane_rowwise_coreml_program_t* ccv_nnc_mfa_ane_rowwise_coreml_find_or_create_program(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t padded_M,
    uint32_t N,
    uint32_t K,
    char* error_out,
    size_t error_out_size)
{
  if (!cache) {
    set_error(error_out, error_out_size, "ANE rowwise cache is not initialized");
    return nullptr;
  }
  const ProgramKey key = {
    .M = padded_M,
    .N = N,
    .K = K,
  };
  auto it = cache->program_cache.find(key);
  if (it == cache->program_cache.end()) {
    std::string error;
    std::unique_ptr<CompiledProgram> program = compile_program(padded_M, N, K, &error);
    if (!program) {
      set_error(error_out, error_out_size, error);
      return nullptr;
    }
    it = cache->program_cache.emplace(key, std::move(program)).first;
  }
  auto* const handle = new ccv_nnc_mfa_ane_rowwise_coreml_program_t();
  handle->program = it->second.get();
  set_error(error_out, error_out_size, "");
  return handle;
}

void ccv_nnc_mfa_ane_rowwise_coreml_program_release(
    ccv_nnc_mfa_ane_rowwise_coreml_program_t* program)
{
  delete program;
}

uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_M(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program)
{
  return program && program->program ? program->program->M : 0;
}

uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_N(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program)
{
  return program && program->program ? program->program->N : 0;
}

uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_K(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program)
{
  return program && program->program ? program->program->K : 0;
}

int ccv_nnc_mfa_ane_rowwise_coreml_evaluate(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program_handle,
    char* error_out,
    size_t error_out_size)
{
  std::string error;
  @autoreleasepool {
    CompiledProgram* const program = program_handle ? program_handle->program : nullptr;
    MLModel* const model = program ? (__bridge MLModel*)program->model : nil;
    NSString* const x_name = program ? (__bridge NSString*)program->x_name : nil;
    NSString* const w_name = program ? (__bridge NSString*)program->w_name : nil;
    NSString* const y_name = program ? (__bridge NSString*)program->y_name : nil;
    if (!cache || !program || !model || !cache->scratch.activation_surface || !cache->scratch.weight_surface ||
        !cache->scratch.output_surface || !x_name || !w_name || !y_name) {
      error = "CoreML rowwise program is missing runtime objects";
      set_error(error_out, error_out_size, error);
      return 0;
    }
    NSArray<NSNumber*>* const activation_shape = make_shape(1, 1, program->K, cache->scratch.M);
    NSArray<NSNumber*>* const weight_shape = make_shape(1, 1, program->N, program->K);
    NSArray<NSNumber*>* const output_shape = make_shape(1, 1, program->N, cache->scratch.M);
    MLMultiArray* const activation_array =
        cache->scratch.activation_pixel_buffer ? create_multiarray_with_pixel_buffer(cache->scratch.activation_pixel_buffer, activation_shape, &error) : nil;
    MLMultiArray* const weight_array =
        cache->scratch.weight_pixel_buffer ? create_multiarray_with_pixel_buffer(cache->scratch.weight_pixel_buffer, weight_shape, &error) : nil;
    MLMultiArray* const output_array =
        cache->scratch.output_pixel_buffer ? create_multiarray_with_pixel_buffer(cache->scratch.output_pixel_buffer, output_shape, &error) : nil;
    if (!activation_array || !weight_array || !output_array) {
      if (error.empty())
        error = "failed to create CoreML multiarray wrappers from IOSurface";
      set_error(error_out, error_out_size, error);
      return 0;
    }
    NSError* ns_error = nil;
    NSDictionary* const inputs = @{
      x_name : [MLFeatureValue featureValueWithMultiArray:activation_array],
      w_name : [MLFeatureValue featureValueWithMultiArray:weight_array],
    };
    MLDictionaryFeatureProvider* const input_provider =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&ns_error];
    if (!input_provider) {
      error = "failed to create CoreML input provider: " + describe_nserror(ns_error);
      set_error(error_out, error_out_size, error);
      return 0;
    }
    MLPredictionOptions* const opts = [[MLPredictionOptions alloc] init];
    if (output_backing_key_supported()) {
      @try {
        [opts setOutputBackings:@{y_name : output_array}];
      } @catch (NSException* exception) {
        [input_provider release];
        [opts release];
        error = exception.reason ? std::string(exception.reason.UTF8String) : "setOutputBackings failed";
        set_error(error_out, error_out_size, error);
        return 0;
      }
    }
    id<MLFeatureProvider> const output_provider = [model predictionFromFeatures:input_provider options:opts error:&ns_error];
    [input_provider release];
    [opts release];
    if (!output_provider) {
      error = "CoreML evaluate failed: " + describe_nserror(ns_error);
      set_error(error_out, error_out_size, error);
      return 0;
    }
    MLMultiArray* result_array = [output_provider featureValueForName:y_name].multiArrayValue;
    if (!result_array) {
      for (NSString* feature_name in output_provider.featureNames) {
        result_array = [output_provider featureValueForName:feature_name].multiArrayValue;
        if (result_array)
          break;
      }
    }
    if (!result_array || !result_array.dataPointer) {
      error = "CoreML output provider does not contain a readable multiarray";
      set_error(error_out, error_out_size, error);
      return 0;
    }
    const size_t result_bytes = (size_t)result_array.count * bytes_per_ml_datatype(result_array.dataType);
    if (result_bytes != cache->scratch.output_surface_bytes) {
      error = "CoreML output size does not match rowwise scratch";
      set_error(error_out, error_out_size, error);
      return 0;
    }
  }
  set_error(error_out, error_out_size, "");
  return 1;
}

mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_weight_scales_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  return cache ? (mtl_buffer_t*)(void*)cache->weight_scales_buffers[cache->active_scale_slot] : nullptr;
}

void ccv_nnc_mfa_ane_rowwise_coreml_begin_gemm_slots(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, int flip_act_scale)
{
  if (!cache) return;
  cache->active_out_slot ^= 1;
  if (flip_act_scale) cache->active_act_scale_slot ^= 1;
}

void ccv_nnc_mfa_ane_rowwise_coreml_wait_active_out_slot(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache)
{
  if (!cache) return;
  id<MTLCommandBuffer> const cb = cache->deq_cbs[cache->active_out_slot];
  if (cb) {
    cache->deq_cbs[cache->active_out_slot] = nil;
    if (cb.status != MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
    [cb release];
  }
}

void ccv_nnc_mfa_ane_rowwise_coreml_record_deq_cb(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, mtl_command_buffer_t* cb_handle)
{
  if (!cache) { if (cb_handle) [bridge_command_buffer(cb_handle) release]; return; }
  const int os = cache->active_out_slot;
  if (cache->deq_cbs[os]) { [cache->deq_cbs[os] release]; cache->deq_cbs[os] = nil; }
  cache->deq_cbs[os] = bridge_command_buffer(cb_handle);
}

int ccv_nnc_mfa_ane_rowwise_coreml_has_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes)
{
  if (!cache || fd < 0)
    return 0;
  std::lock_guard<std::mutex> lk(cache->preblit_mutex);
  return ((cache->preblit_inflight || cache->preblit_ready) &&
          cache->preblit_fd == fd && cache->preblit_file_offset == file_offset &&
          cache->preblit_N == N && cache->preblit_K == K &&
          cache->preblit_scale_offset == scale_offset && cache->preblit_scale_bytes == scale_bytes) ? 1 : 0;
}

int ccv_nnc_mfa_ane_rowwise_coreml_consume_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes)
{
  if (!cache)
    return 0;
  const auto _wt0 = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lk(cache->preblit_mutex);
  cache->preblit_cv.wait(lk, [&]() { return !cache->preblit_inflight; });
  const auto _wt1 = std::chrono::steady_clock::now();
  cache->pb_wait_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_wt1 - _wt0).count(), std::memory_order_relaxed);
  const bool hit =
      cache->preblit_ready &&
      cache->preblit_surface != nullptr &&
      fd >= 0 &&
      cache->preblit_fd == fd &&
      cache->preblit_file_offset == file_offset &&
      cache->preblit_N == N &&
      cache->preblit_K == K &&
      cache->preblit_scale_offset == scale_offset &&
      cache->preblit_scale_bytes == scale_bytes &&
      (scale_bytes == 0 || cache->weight_scales_buffers[cache->preblit_scale_slot] != nil);
  cache->preblit_ready = false;
  if (hit) {
    cache->active_weight_slot = cache->preblit_slot;
    cache->prev2_scale_slot = cache->prev_scale_slot;
    cache->prev_scale_slot = cache->active_scale_slot;
    cache->active_scale_slot = cache->preblit_scale_slot;
    cache->scratch.weight_surface = cache->preblit_surface->surface;
    cache->scratch.weight_pixel_buffer = cache->preblit_surface->pixel_buffer;
    cache->scratch.weight_surface_buffer = cache->preblit_surface->buffer;
    cache->scratch.weight_N = N;
    cache->scratch.weight_K = K;
    cache->scratch.weight_slot = cache->active_weight_slot;
    cache->scratch.weight_surface_bytes = (size_t)N * K * sizeof(int8_t);
  }
  return hit ? 1 : 0;
}

static bool pread_exact(const int fd, uint8_t* const dst, const size_t len, const off_t off)
{
  size_t done = 0;
  while (done < len) {
    const ssize_t n = pread(fd, dst + done, len - done, off + (off_t)done);
    if (n > 0) done += (size_t)n;
    else if (n < 0 && errno == EINTR) continue;
    else return false;
  }
  return true;
}

void ccv_nnc_mfa_ane_rowwise_coreml_start_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes)
{
  if (!cache || fd < 0 || !N || !K || !cache->preblit_cpu_queue || !cache->preblit_mtl_queue || !cache->device)
    return;
  int slot = 0;
  int s_slot = 0;
  {
    std::lock_guard<std::mutex> lk(cache->preblit_mutex);
    if (cache->preblit_inflight)
      return;
    slot = cache->active_weight_slot ^ 1;
    while (s_slot == cache->active_scale_slot || s_slot == cache->prev_scale_slot || s_slot == cache->prev2_scale_slot)
      ++s_slot;
    cache->preblit_inflight = true;
    cache->preblit_ready = false;
    cache->preblit_fd = fd;
    cache->preblit_file_offset = file_offset;
    cache->preblit_N = N;
    cache->preblit_K = K;
    cache->preblit_scale_offset = scale_offset;
    cache->preblit_scale_bytes = scale_bytes;
    cache->preblit_slot = slot;
    cache->preblit_scale_slot = s_slot;
    cache->preblit_surface = nullptr;
  }
  CVPixelBufferRef const exclude_pb = cache->scratch.weight_pixel_buffer;
  dispatch_async(cache->preblit_cpu_queue, ^{
    bool ok = false;
    CachedSurface* dst_out = nullptr;
    @autoreleasepool {
      const auto _pt0 = std::chrono::steady_clock::now();
      const size_t weight_bytes = (size_t)N * K * sizeof(int8_t);
      const size_t rad_bytes = scale_bytes > 0 ? (scale_offset + scale_bytes) : weight_bytes;
      id<MTLDevice> const dev = (__bridge id<MTLDevice>)(void*)cache->device;
      std::string err;
      CachedSurface* const dst = find_or_create_cached_surface(
          &cache->weight_surface_cache, cache->device, K, N, MLMultiArrayDataTypeInt8, &err, exclude_pb);
      dst_out = dst;
      if (scale_bytes > 0 && (!cache->weight_scales_buffers[s_slot] || cache->weight_scales_caps[s_slot] < scale_bytes)) {
        if (cache->weight_scales_buffers[s_slot]) { [cache->weight_scales_buffers[s_slot] release]; cache->weight_scales_buffers[s_slot] = nil; cache->weight_scales_caps[s_slot] = 0; }
        cache->weight_scales_buffers[s_slot] = [dev newBufferWithLength:scale_bytes options:MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared];
        cache->weight_scales_caps[s_slot] = cache->weight_scales_buffers[s_slot] ? scale_bytes : 0;
      }
      uint8_t* const scale_ptr = (scale_bytes > 0 && cache->weight_scales_buffers[s_slot]) ? (uint8_t*)cache->weight_scales_buffers[s_slot].contents : nullptr;
      const auto _pt1 = std::chrono::steady_clock::now();
      cache->pb_surf_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_pt1 - _pt0).count(), std::memory_order_relaxed);
      if (dst && dst->pixel_buffer && (scale_bytes == 0 || scale_ptr) &&
          CVPixelBufferLockBaseAddress(dst->pixel_buffer, 0) == kCVReturnSuccess) {
        uint8_t* const dst_ptr = (uint8_t*)CVPixelBufferGetBaseAddress(dst->pixel_buffer);
        const size_t dst_bpr = CVPixelBufferGetBytesPerRow(dst->pixel_buffer);
        const size_t dst_rows = CVPixelBufferGetHeight(dst->pixel_buffer);
        if (dst_ptr && dst_bpr == K && dst_rows >= N) {
          struct radvisory rad = { file_offset, (int)std::min(rad_bytes, (size_t)(256u << 20)) };
          (void)fcntl(fd, F_RDADVISE, &rad);
          const uint32_t chunks = (weight_bytes >= (32u << 20)) ? 4u : ((weight_bytes >= (16u << 20)) ? 2u : 1u);
          if (chunks > 1) {
            std::atomic<bool> all_ok{true};
            std::atomic<bool>* const okp = &all_ok;
            const size_t step = (weight_bytes / chunks) & ~(size_t)4095;
            dispatch_group_t const grp = dispatch_group_create();
            for (uint32_t ci = 1; ci < chunks; ++ci) {
              const size_t off = (size_t)ci * step;
              const size_t len = (ci + 1 == chunks) ? (weight_bytes - off) : step;
              const bool read_scales = (ci + 1 == chunks) && (scale_ptr != nullptr);
              dispatch_group_async(grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                const bool r = pread_exact(fd, dst_ptr + off, len, file_offset + (off_t)off) &&
                    (!read_scales || pread_exact(fd, scale_ptr, scale_bytes, file_offset + (off_t)scale_offset));
                if (!r) okp->store(false, std::memory_order_relaxed);
              });
            }
            if (!pread_exact(fd, dst_ptr, step, file_offset))
              all_ok.store(false, std::memory_order_relaxed);
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            dispatch_release(grp);
            ok = all_ok.load(std::memory_order_relaxed);
          } else {
            ok = pread_exact(fd, dst_ptr, weight_bytes, file_offset) &&
                (!scale_ptr || pread_exact(fd, scale_ptr, scale_bytes, file_offset + (off_t)scale_offset));
          }
        }
        const auto _pt2 = std::chrono::steady_clock::now();
        cache->pb_map_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_pt2 - _pt1).count(), std::memory_order_relaxed);
        CVPixelBufferUnlockBaseAddress(dst->pixel_buffer, 0);
        const auto _pt3 = std::chrono::steady_clock::now();
        cache->pb_blit_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_pt3 - _pt2).count(), std::memory_order_relaxed);
      }
    }
    {
      std::lock_guard<std::mutex> lk(cache->preblit_mutex);
      cache->preblit_surface = ok ? dst_out : nullptr;
      cache->preblit_ready = ok;
      cache->preblit_inflight = false;
    }
    cache->preblit_cv.notify_all();
  });
}

uint64_t ccv_nnc_mfa_ane_rowwise_coreml_consume_attn_prof(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache) {
  return cache ? cache->ane_attn_ns.exchange(0, std::memory_order_relaxed) : 0;
}

int ccv_nnc_mfa_ane_rowwise_coreml_run_gqa_attention(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_buffer_t* q, size_t q_offset,
    mtl_buffer_t* k, size_t k_offset,
    mtl_buffer_t* v, size_t v_offset,
    mtl_buffer_t* o, size_t o_offset,
    uint32_t R, uint32_t C, uint32_t Hq, uint32_t Hk, uint32_t D,
    float scale, ccv_nnc_stream_context_t* stream_context)
{
  if (!cache || !q || !k || !v || !o || !stream_context || D != 128 || R != C || R < 1024 ||
      Hk == 0 || Hk > 12 || (Hq % Hk) != 0 || (Hq / Hk) > 4 || ((q_offset | k_offset | v_offset | o_offset) & 3) != 0)
    return 0;
  const auto _at0 = std::chrono::steady_clock::now();
  if (!ensure_attn_state(cache, R, Hq, Hk, D))
    return 0;
  AttnState& a = cache->attn;
  const size_t q_bytes = (size_t)R * Hq * D * sizeof(uint16_t);
  const size_t kv_bytes = (size_t)R * Hk * D * sizeof(uint16_t);
  const bool unit_scale = (scale > 0.999999f && scale < 1.000001f);
  if (!unit_scale && (k_offset & 7) != 0)
    return 0;
  mtl_command_batch_t* const cb = ccv_nnc_stream_context_start_command_batch(stream_context);
  if (!cb) return 0;
  id<MTLCommandBuffer> const mtl_cb = bridge_command_buffer(cb->commandBuffer);
  if (cb->commandEncoder) { cb->commandEncoder->endEncoding(); cb->commandEncoder = nullptr; }
  id<MTLBlitCommandEncoder> const be = [mtl_cb blitCommandEncoder];
  if (!be) { ccv_nnc_stream_context_finish_command_batch(stream_context, cb); return 0; }
  [be copyFromBuffer:(__bridge id<MTLBuffer>)(void*)q sourceOffset:q_offset toBuffer:(__bridge id<MTLBuffer>)(void*)a.q_buf destinationOffset:0 size:q_bytes];
  [be copyFromBuffer:(__bridge id<MTLBuffer>)(void*)v sourceOffset:v_offset toBuffer:(__bridge id<MTLBuffer>)(void*)a.v_buf destinationOffset:0 size:kv_bytes];
  if (unit_scale)
    [be copyFromBuffer:(__bridge id<MTLBuffer>)(void*)k sourceOffset:k_offset toBuffer:(__bridge id<MTLBuffer>)(void*)a.k_buf destinationOffset:0 size:kv_bytes];
  [be endEncoding];
  if (!unit_scale) {
    id<MTLComputeCommandEncoder> const enc = [mtl_cb computeCommandEncoder];
    if (!enc) { ccv_nnc_stream_context_finish_command_batch(stream_context, cb); return 0; }
    [enc useResource:(__bridge id<MTLBuffer>)(void*)k usage:MTLResourceUsageRead];
    [enc useResource:(__bridge id<MTLBuffer>)(void*)a.k_buf usage:MTLResourceUsageWrite];
    [enc setComputePipelineState:a.scale_q];
    [enc setBuffer:(__bridge id<MTLBuffer>)(void*)k offset:k_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)(void*)a.k_buf offset:0 atIndex:1];
    const uint32_t count4 = (uint32_t)(kv_bytes >> 3);
    AttnPackParams pq{count4, scale};
    [enc setBytes:&pq length:sizeof(pq) atIndex:2];
    const NSUInteger tg = std::min<NSUInteger>(256, [a.scale_q maxTotalThreadsPerThreadgroup]);
    [enc dispatchThreads:MTLSizeMake(count4, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
  }
  char err_buf[512] = {};
  if (!ccv_nnc_mfa_ane_rowwise_finish_command_batch_and_wait(stream_context, cb, 0, err_buf, sizeof(err_buf))) {
    log_attn_err("pack_wait", err_buf); return 0;
  }
  bool eval_ok = true;
  @autoreleasepool {
    std::string err;
    NSArray<NSNumber*>* const qshp = make_shape(1, 1, R, Hq * D);
    NSArray<NSNumber*>* const kvshp = make_shape(1, 1, R, Hk * D);
    MLMultiArray* const qa = create_multiarray_with_pixel_buffer(a.q_px, qshp, &err);
    MLMultiArray* const ka = create_multiarray_with_pixel_buffer(a.k_px, kvshp, &err);
    MLMultiArray* const va = create_multiarray_with_pixel_buffer(a.v_px, kvshp, &err);
    MLMultiArray* const oa = create_multiarray_with_pixel_buffer(a.o_px, qshp, &err);
    if (!qa || !ka || !va || !oa) { eval_ok = false; }
    if (eval_ok) {
      NSError* ns_err = nil;
      MLDictionaryFeatureProvider* const prov = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"q":[MLFeatureValue featureValueWithMultiArray:qa],
                               @"k":[MLFeatureValue featureValueWithMultiArray:ka],
                               @"v":[MLFeatureValue featureValueWithMultiArray:va]} error:&ns_err];
      MLPredictionOptions* const opts = [[MLPredictionOptions alloc] init];
      if (output_backing_key_supported()) [opts setOutputBackings:@{@"mm": oa}];
      id<MLFeatureProvider> const out = prov ? [a.model predictionFromFeatures:prov options:opts error:&ns_err] : nil;
      [prov release]; [opts release];
      if (!out) { log_attn_err("eval", describe_nserror(ns_err)); eval_ok = false; }
    }
  }
  if (!eval_ok) return 0;
  mtl_command_batch_t* const ucb = ccv_nnc_stream_context_start_command_batch(stream_context);
  if (!ucb) return 0;
  if (ucb->commandEncoder) { ucb->commandEncoder->endEncoding(); ucb->commandEncoder = nullptr; }
  id<MTLBlitCommandEncoder> const ube = [bridge_command_buffer(ucb->commandBuffer) blitCommandEncoder];
  if (!ube) { ccv_nnc_stream_context_finish_command_batch(stream_context, ucb); return 0; }
  [ube copyFromBuffer:(__bridge id<MTLBuffer>)(void*)a.o_buf sourceOffset:0 toBuffer:(__bridge id<MTLBuffer>)(void*)o destinationOffset:o_offset size:q_bytes];
  [ube endEncoding];
  if (!ccv_nnc_mfa_ane_rowwise_finish_command_batch_async(stream_context, ucb, err_buf, sizeof(err_buf)))
    return 0;
  const auto _at1 = std::chrono::steady_clock::now();
  cache->ane_attn_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(_at1 - _at0).count(), std::memory_order_relaxed);
  return 1;
}

void ccv_nnc_mfa_ane_rowwise_coreml_consume_preblit_prof(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint64_t* wait_ns_out, uint64_t* map_ns_out, uint64_t* surf_ns_out, uint64_t* blit_ns_out) {
  if (!cache) return;
  if (wait_ns_out) *wait_ns_out = cache->pb_wait_ns.exchange(0, std::memory_order_relaxed);
  if (map_ns_out) *map_ns_out = cache->pb_map_ns.exchange(0, std::memory_order_relaxed);
  if (surf_ns_out) *surf_ns_out = cache->pb_surf_ns.exchange(0, std::memory_order_relaxed);
  if (blit_ns_out) *blit_ns_out = cache->pb_blit_ns.exchange(0, std::memory_order_relaxed);
}

int ccv_nnc_mfa_ane_rowwise_coreml_append_weight_upload(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_command_batch_t* command_batch,
    mtl_buffer_t* weight,
    size_t weight_offset,
    size_t weight_bytes,
    char* error_out,
    size_t error_out_size)
{
  if (!cache || !command_batch || !command_batch->commandBuffer || !weight ||
      !cache->scratch.weight_surface_buffer) {
    set_error(error_out, error_out_size, "failed to append weight upload to quantize command batch");
    return 0;
  }
  if (command_batch->commandEncoder) {
    command_batch->commandEncoder->endEncoding();
    command_batch->commandEncoder = nullptr;
  }
  id<MTLBlitCommandEncoder> const blit_encoder =
      [bridge_command_buffer(command_batch->commandBuffer) blitCommandEncoder];
  if (!blit_encoder) {
    set_error(error_out, error_out_size, "failed to create blit encoder for weight upload");
    return 0;
  }
  [blit_encoder copyFromBuffer:(__bridge id<MTLBuffer>)(void*)weight
                  sourceOffset:weight_offset
                      toBuffer:(__bridge id<MTLBuffer>)(void*)cache->scratch.weight_surface_buffer
             destinationOffset:0
                          size:weight_bytes];
  [blit_encoder endEncoding];
  return 1;
}

int ccv_nnc_mfa_ane_rowwise_fast_fence_prepare(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    char* error_out,
    size_t error_out_size)
{
  std::string error;
  const bool ok = cache && ensure_fast_fence(&cache->fast_fence, cache->device, &error);
  set_error(error_out, error_out_size, ok ? std::string() : error);
  return ok ? 1 : 0;
}

uint32_t ccv_nnc_mfa_ane_rowwise_fast_fence_next_value(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    const uint32_t fence_index)
{
  if (!cache || fence_index >= kFastFenceLaneCount)
    return 0;
  return ++cache->fast_fence.next_values[fence_index];
}

int ccv_nnc_mfa_ane_rowwise_fast_fence_append_update(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_command_batch_t* command_batch,
    const uint32_t fence_index,
    const uint32_t value,
    char* error_out,
    size_t error_out_size)
{
  if (!cache || !command_batch || !command_batch->commandBuffer ||
      fence_index >= kFastFenceLaneCount || value == 0) {
    set_error(error_out, error_out_size, "failed to append fast fence update");
    return 0;
  }
  std::string error;
  if (!ensure_fast_fence(&cache->fast_fence, cache->device, &error)) {
    set_error(error_out, error_out_size, error);
    return 0;
  }
  if (command_batch->commandEncoder) {
    command_batch->commandEncoder->endEncoding();
    command_batch->commandEncoder = nullptr;
  }
  id<MTLComputeCommandEncoder> const encoder =
      [bridge_command_buffer(command_batch->commandBuffer) computeCommandEncoder];
  if (!encoder) {
    set_error(error_out, error_out_size, "failed to create fast fence update encoder");
    return 0;
  }
  bool encoded_coherent_input = false;
  const auto encode_coherent_buffer = [&](mtl_buffer_t* const buffer, const size_t bytes) {
    if (!buffer || bytes == 0)
      return;
    const uint32_t words = (uint32_t)((bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
    if (words == 0)
      return;
    const NSUInteger threads_per_threadgroup =
        std::min<NSUInteger>(1024, [cache->fast_fence.coherent_pipeline maxTotalThreadsPerThreadgroup]);
    [encoder setComputePipelineState:cache->fast_fence.coherent_pipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)(void*)buffer offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup, 1, 1)];
    encoded_coherent_input = true;
  };
  // These IOSurface-backed buffers cross from Metal to CoreML/ANE. The counter
  // only orders execution; this touch mirrors MLX's fast-sync visibility step.
  encode_coherent_buffer(cache->scratch.activation_surface_buffer, cache->scratch.activation_surface_bytes);
  encode_coherent_buffer(cache->scratch.weight_surface_buffer, cache->scratch.weight_surface_bytes);
  if (encoded_coherent_input)
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
  [encoder setComputePipelineState:cache->fast_fence.update_pipeline];
  [encoder setBuffer:(__bridge id<MTLBuffer>)(void*)cache->fast_fence.timestamps
              offset:sizeof(uint32_t) * fence_index
             atIndex:0];
  [encoder setBytes:&value length:sizeof(value) atIndex:1];
  [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [encoder endEncoding];
  set_error(error_out, error_out_size, "");
  return 1;
}

int ccv_nnc_mfa_ane_rowwise_fast_fence_cpu_wait(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    const uint32_t fence_index,
    const uint32_t value,
    char* error_out,
    size_t error_out_size)
{
  if (!cache || fence_index >= kFastFenceLaneCount || value == 0) {
    set_error(error_out, error_out_size, "failed to wait on fast fence");
    return 0;
  }
  std::atomic_uint* const values = fast_fence_cpu_values(&cache->fast_fence);
  if (!values) {
    set_error(error_out, error_out_size, "fast fence timestamp buffer is not available");
    return 0;
  }
  while (values[fence_index].load(std::memory_order_acquire) < value) {
  }
  set_error(error_out, error_out_size, "");
  return 1;
}

mtl_command_buffer_t* ccv_nnc_mfa_ane_rowwise_finish_command_batch_for_wait(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    int use_mps_wrapper,
    char* error_out,
    size_t error_out_size);

int ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer(
    mtl_command_buffer_t* command_buffer_handle,
    char* error_out,
    size_t error_out_size);

int ccv_nnc_mfa_ane_rowwise_finish_command_batch_and_wait(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    int use_mps_wrapper,
    char* error_out,
    size_t error_out_size)
{
  mtl_command_buffer_t* const wait_command_buffer =
      ccv_nnc_mfa_ane_rowwise_finish_command_batch_for_wait(
          stream_context,
          command_batch,
          use_mps_wrapper,
          error_out,
          error_out_size);
  if (!wait_command_buffer)
    return 0;
  return ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer(
      wait_command_buffer,
      error_out,
      error_out_size);
}

mtl_command_buffer_t* ccv_nnc_mfa_ane_rowwise_finish_command_batch_for_wait(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    int use_mps_wrapper,
    char* error_out,
    size_t error_out_size)
{
  if (!command_batch) {
    set_error(error_out, error_out_size, "command batch is not available");
    return nullptr;
  }
  if (use_mps_wrapper) {
    id const mps_command_buffer =
        ccv_nnc_stream_context_finish_command_batch_encoding_and_return_mps_command_buffer(stream_context, command_batch);
    id<MTLCommandBuffer> const command_buffer =
        [((id<MTLCommandBuffer> (*)(id, SEL))objc_msgSend)(mps_command_buffer, @selector(commandBuffer)) retain];
    ccv_nnc_stream_context_finish_mps_command_buffer(stream_context, mps_command_buffer);
    ccv_nnc_stream_context_commit(stream_context);
    set_error(error_out, error_out_size, "");
    return (mtl_command_buffer_t*)(void*)command_buffer;
  }
  id<MTLCommandBuffer> const command_buffer = [bridge_command_buffer(command_batch->commandBuffer) retain];
  ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
  ccv_nnc_stream_context_commit(stream_context);
  set_error(error_out, error_out_size, "");
  return (mtl_command_buffer_t*)(void*)command_buffer;
}

int ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer_prof(
    mtl_command_buffer_t* command_buffer_handle,
    uint64_t* gpu_ns_out,
    char* error_out,
    size_t error_out_size)
{
  if (gpu_ns_out) *gpu_ns_out = 0;
  id<MTLCommandBuffer> const command_buffer = bridge_command_buffer(command_buffer_handle);
  if (!command_buffer) {
    set_error(error_out, error_out_size, "command buffer is not available");
    return 0;
  }
  if (command_buffer.status != MTLCommandBufferStatusCompleted)
    [command_buffer waitUntilCompleted];
  if (command_buffer.status != MTLCommandBufferStatusCompleted) {
    [command_buffer release];
    set_error(error_out, error_out_size, "command buffer execution failed");
    return 0;
  }
  if (gpu_ns_out) {
    const double dt = command_buffer.GPUEndTime - command_buffer.GPUStartTime;
    *gpu_ns_out = (dt > 0.0) ? (uint64_t)(dt * 1e9) : 0;
  }
  [command_buffer release];
  set_error(error_out, error_out_size, "");
  return 1;
}

int ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer(
    mtl_command_buffer_t* command_buffer_handle,
    char* error_out,
    size_t error_out_size)
{
  return ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer_prof(command_buffer_handle, nullptr, error_out, error_out_size);
}

int ccv_nnc_mfa_ane_rowwise_finish_command_batch_async(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    char* error_out,
    size_t error_out_size)
{
  if (!command_batch) {
    set_error(error_out, error_out_size, "command batch is not available");
    return 0;
  }
  ccv_nnc_stream_context_finish_command_batch(stream_context, command_batch);
  set_error(error_out, error_out_size, "");
  return 1;
}

} // extern "C"
