#ifndef GUARD_ccv_nnc_mfa_ane_rowwise_coreml_hpp
#define GUARD_ccv_nnc_mfa_ane_rowwise_coreml_hpp

#include <stddef.h>
#include <stdint.h>

#include "ccv_nnc_mfa_defines.hpp"

typedef struct ccv_nnc_stream_context_s ccv_nnc_stream_context_t;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ccv_nnc_mfa_ane_rowwise_coreml_cache_s ccv_nnc_mfa_ane_rowwise_coreml_cache_t;
typedef struct ccv_nnc_mfa_ane_rowwise_coreml_program_s ccv_nnc_mfa_ane_rowwise_coreml_program_t;

ccv_nnc_mfa_ane_rowwise_coreml_cache_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_create(mtl_device_t* device);
void ccv_nnc_mfa_ane_rowwise_coreml_cache_destroy(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);

int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t padded_M,
    uint32_t N,
    uint32_t K,
    char* error_out,
    size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_io_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t padded_M, uint32_t N, uint32_t K, char* error_out, size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_coreml_cache_ensure_weight_scratch(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t N, uint32_t K, char* error_out, size_t error_out_size);

mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_activation_surface_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_output_surface_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_activation_scales_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
mtl_buffer_t* ccv_nnc_mfa_ane_rowwise_coreml_cache_weight_scales_buffer(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
void ccv_nnc_mfa_ane_rowwise_coreml_begin_gemm_slots(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, int flip_act_scale);
void ccv_nnc_mfa_ane_rowwise_coreml_wait_active_out_slot(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
void ccv_nnc_mfa_ane_rowwise_coreml_record_deq_cb(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache, mtl_command_buffer_t* cb);

ccv_nnc_mfa_ane_rowwise_coreml_program_t* ccv_nnc_mfa_ane_rowwise_coreml_find_or_create_program(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t padded_M,
    uint32_t N,
    uint32_t K,
    char* error_out,
    size_t error_out_size);
void ccv_nnc_mfa_ane_rowwise_coreml_program_release(
    ccv_nnc_mfa_ane_rowwise_coreml_program_t* program);

uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_M(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program);
uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_N(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program);
uint32_t ccv_nnc_mfa_ane_rowwise_coreml_program_K(
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program);

int ccv_nnc_mfa_ane_rowwise_coreml_evaluate(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    const ccv_nnc_mfa_ane_rowwise_coreml_program_t* program,
    char* error_out,
    size_t error_out_size);

int ccv_nnc_mfa_ane_rowwise_coreml_append_weight_upload(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_command_batch_t* command_batch,
    mtl_buffer_t* weight,
    size_t weight_offset,
    size_t weight_bytes,
    char* error_out,
    size_t error_out_size);

int ccv_nnc_mfa_ane_rowwise_coreml_has_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes);
int ccv_nnc_mfa_ane_rowwise_coreml_consume_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes);
void ccv_nnc_mfa_ane_rowwise_coreml_start_preblit(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    int fd, off_t file_offset, uint32_t N, uint32_t K, size_t scale_offset, size_t scale_bytes);
uint64_t ccv_nnc_mfa_ane_rowwise_coreml_consume_attn_prof(ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache);
int ccv_nnc_mfa_ane_rowwise_coreml_run_gqa_attention(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_buffer_t* q, size_t q_offset,
    mtl_buffer_t* k, size_t k_offset,
    mtl_buffer_t* v, size_t v_offset,
    mtl_buffer_t* o, size_t o_offset,
    uint32_t R, uint32_t C, uint32_t Hq, uint32_t Hk, uint32_t D,
    float scale, ccv_nnc_stream_context_t* stream_context);
void ccv_nnc_mfa_ane_rowwise_coreml_consume_preblit_prof(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint64_t* wait_ns_out, uint64_t* map_ns_out, uint64_t* surf_ns_out, uint64_t* blit_ns_out);

int ccv_nnc_mfa_ane_rowwise_fast_fence_prepare(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    char* error_out,
    size_t error_out_size);
uint32_t ccv_nnc_mfa_ane_rowwise_fast_fence_next_value(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t fence_index);
int ccv_nnc_mfa_ane_rowwise_fast_fence_append_update(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    mtl_command_batch_t* command_batch,
    uint32_t fence_index,
    uint32_t value,
    char* error_out,
    size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_fast_fence_cpu_wait(
    ccv_nnc_mfa_ane_rowwise_coreml_cache_t* cache,
    uint32_t fence_index,
    uint32_t value,
    char* error_out,
    size_t error_out_size);

mtl_command_buffer_t* ccv_nnc_mfa_ane_rowwise_finish_command_batch_for_wait(
    ccv_nnc_stream_context_t* stream_context, mtl_command_batch_t* command_batch,
    int use_mps_wrapper, char* error_out, size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer_prof(
    mtl_command_buffer_t* command_buffer_handle, uint64_t* gpu_ns_out, char* error_out, size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_wait_and_release_command_buffer(
    mtl_command_buffer_t* command_buffer_handle, char* error_out, size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_finish_command_batch_and_wait(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    int use_mps_wrapper,
    char* error_out,
    size_t error_out_size);
int ccv_nnc_mfa_ane_rowwise_finish_command_batch_async(
    ccv_nnc_stream_context_t* stream_context,
    mtl_command_batch_t* command_batch,
    char* error_out,
    size_t error_out_size);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
