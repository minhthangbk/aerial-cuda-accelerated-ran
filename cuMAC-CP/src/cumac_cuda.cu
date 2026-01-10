/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Standard C library includes for input/output and memory operations
#include <stdio.h>     // Standard I/O functions (printf, etc.)
#include <stdlib.h>    // Standard library functions (malloc, free, etc.)
#include <string.h>    // String manipulation functions (memcpy, memset, etc.)
#include <cuda_runtime_api.h>  // CUDA runtime API for GPU operations

// cuMAC Control Plane CUDA helper functions header
#include "cumac_cuda.hpp"

// Define logging tag for this module - "CUMCP.TASK" used for filtering logs
#define TAG (NVLOG_TAG_BASE_CUMAC_CP + 5) // "CUMCP.TASK"

// Number of CUDA threads per block for all kernels in this file
// 32 is chosen for efficient warp execution (1 warp = 32 threads)
#define N_THREAD_PER_BLOCK 32

// Macro to calculate byte offset of a member within a structure
// Calculates offset by casting NULL pointer to structure type and taking address of member
#define offset_of(st, m) ((size_t)&(((st *)0)->m))

// Macro to get offset of a member in cumac_tti_req_buf_offsets_t structure
// Used for accessing buffer offsets in per-cell request descriptors
#define req_offset(member) ((size_t)&(((cumac_tti_req_buf_offsets_t *)0)->member))

/**
 * Check for CUDA errors from previous CUDA API calls
 * @param file - Source file name where check is performed
 * @param line - Line number where check is performed
 * @return cudaError - Last error code
 *
 * This function retrieves the last CUDA error and logs it if not cudaSuccess.
 * It's used internally by checkLastCudaError() macro for error tracking.
 */
inline cudaError __checkLastCudaError(const char* file, int line)
{
    cudaError lastErr = cudaGetLastError();  // Get last CUDA error from error stack
    if(lastErr != cudaSuccess)  // Check if there was an error
    {
        // Log error with file location and CUDA error string description
        NVLOGE_FMT(TAG, AERIAL_NVIPC_API_EVENT, "Error at {} line {}: {}", file, line, cudaGetErrorString(lastErr));
    }
    return lastErr;  // Return error code for caller inspection
}

// Macro to check last CUDA error with automatic file/line tracking
// Expands to function call with __FILE__ and __LINE__ compiler macros
#define checkLastCudaError() __checkLastCudaError(__FILE__, __LINE__)

// Macro for basic error handling - prints error location but doesn't abort
// Used in older code, prefer CHECK_CUDA_ERR for production
#define HANDLE_ERROR(x)                                                                 \
    do                                                                                  \
    {                                                                                   \
        if((x) != cudaSuccess) { printf("Error %s line%d\n", __FUNCTION__, __LINE__); } \
    } while(0)

// Null handler macro - currently does nothing (placeholder for future null checks)
#define HANDLE_NULL(x)

/**
 * CUDA kernel to copy average rate values from active UE array to scheduled UE array
 * @param avgRatesActUe - Source array containing average rates for all active UEs (GPU memory)
 * @param avgRates - Destination array for scheduled UEs' average rates (GPU memory)
 * @param setSchdUePerCellTTI - Array of scheduled UE indices (GPU memory)
 * @param number - Number of scheduled UEs to process
 *
 * This kernel implements a grid-stride loop pattern for efficient GPU parallelization.
 * Each thread processes multiple elements (stride = gridDim.x * blockDim.x) to handle
 * cases where number of elements exceeds number of threads.
 *
 * Used in PRB_ALLOCATION task to map average rates from active UE IDs to scheduled UE positions.
 */
static __global__ void gpu_copy_avgRates(float *avgRatesActUe, float *avgRates, uint16_t *setSchdUePerCellTTI, uint32_t number)
{
    // Calculate global thread index within entire grid
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate grid stride (total number of threads in grid)
    // Allows threads to process multiple elements in grid-stride loop
    int stride = blockDim.x * gridDim.x;

    // Grid-stride loop: each thread processes elements at index, index+stride, index+2*stride, ...
    // This pattern ensures good load balancing regardless of number vs. grid size
    for (int i = index; i < number; i += stride)
    {
        // Get UE ID from scheduled UE array at position i
        uint16_t ue_id = *(setSchdUePerCellTTI + i);

        // TODO: add range check to validate ue_id < total_active_ues
        // Currently assumes ue_id is valid, could cause out-of-bounds access

        // Copy average rate from active UE array position ue_id to scheduled position i
        *(avgRates + i) = *(avgRatesActUe + ue_id);
    }
}

/**
 * CUDA kernel to copy transport block error status from active UE array to scheduled UE array
 * @param tbErrLastActUe - Source array containing TB error status for all active UEs (GPU memory)
 * @param tbErrLast - Destination array for scheduled UEs' TB error status (GPU memory)
 * @param setSchdUePerCellTTI - Array of scheduled UE indices (GPU memory)
 * @param number - Number of scheduled UEs to process
 *
 * Similar to gpu_copy_avgRates but copies int8_t TB error values instead of float rates.
 * TB error status is used for link adaptation and HARQ retransmission decisions.
 *
 * Used in MCS_SELECTION task to provide error history for modulation/coding scheme selection.
 */
static __global__ void gpu_copy_tbErrLast(int8_t *tbErrLastActUe, int8_t *tbErrLast, uint16_t *setSchdUePerCellTTI, uint32_t number)
{
    // Calculate global thread index
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    // Calculate grid stride for grid-stride loop pattern
    int stride = blockDim.x * gridDim.x;

    // Process elements with grid-stride loop
    for (int i = index; i < number; i += stride)
    {
        // Get UE ID from scheduled UE array
        uint16_t ue_id = *(setSchdUePerCellTTI + i);

        // TODO: add range check to validate ue_id

        // Copy TB error status from active UE position to scheduled position
        *(tbErrLast + i) = *(tbErrLastActUe + ue_id);
    }
}

/**
 * CUDA device function to set cell association matrix elements
 * @param group_data - Pointer to group buffer for cell association data (GPU memory)
 * @param cell_descs - Array of per-cell descriptor structures (GPU memory)
 * @param data_num - Total number of elements in group buffer
 * @param cell_num - Number of cells in cell group
 *
 * This device function (callable only from other kernels) implements a parallel memset pattern
 * for initializing cell association matrices. It sets diagonal elements to 1 (UE associated
 * with its serving cell) and off-diagonal elements to 0 (not associated with other cells).
 *
 * Thread assignment: Each thread is assigned to one cell based on thread ID modulo cell_num.
 * Work division: The buffer is divided into sections, each thread processes one section.
 *
 * The association matrix layout:
 *   - data_num = nCell * nUe or nCell * nActiveUe
 *   - Each cell has a block of nUe or nActiveUe elements
 *   - Element at [cell_id, ue_id] = 1 if UE belongs to cell, 0 otherwise
 */
template <typename T>
static __device__ void gpu_memset_element(T *group_data, cell_desc_t *cell_descs, uint32_t data_num, uint32_t cell_num)
{
    // Calculate global thread ID across entire grid
    uint32_t total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Assign this thread to a specific cell (round-robin assignment)
    uint32_t cell_id = total_thread_id % cell_num;

    // Get grid dimensions for calculating work distribution
    uint32_t numBlocks = gridDim.x;          // Number of thread blocks
    uint32_t threadsPerBlock = blockDim.x;   // Threads per block

    // Calculate number of elements per cell
    uint32_t cell_buf_num = data_num / cell_num;

    // Calculate section information for work distribution
    // Each cell's data is divided into multiple sections for parallel processing
    uint32_t total_threads = numBlocks * threadsPerBlock;  // Total threads in grid
    uint32_t threads_per_cell = total_threads / cell_num;  // Threads assigned to each cell
    uint32_t section_id = total_thread_id / cell_num;      // Which section this thread handles
    uint32_t section_size = (cell_buf_num + threads_per_cell - 1) / threads_per_cell;  // Elements per section (rounded up)

    // Commented debug printf - shows thread assignment and section calculation
    // printf("%s %02u-%02u: data_num=%u cell_buf_num=%u cell_num %u-%u section %u-%u section_size=%u\n", __func__, blockIdx.x, threadIdx.x,
    //     data_num, cell_buf_num, cell_num, cell_id, threads_per_cell, section_id, section_size);

    // Calculate starting offset for this thread's section within its assigned cell
    uint32_t cell_section_offset = section_id * section_size;

    // Commented old implementation using cell_descs - now uses direct calculation
    // uint32_t src_home_offset = *reinterpret_cast<uint32_t *>((reinterpret_cast<uint8_t *>(&cell_descs[cell_id].offsets) + offset));
    // T *src_base = reinterpret_cast<T *>(cell_descs[cell_id].home + src_home_offset) + cell_section_offset;
    // T *dst_base = group_data + cell_buf_num * cell_id + cell_section_offset;

    // Calculate absolute offset in group buffer for this section
    uint32_t section_offset = cell_buf_num * cell_id + cell_section_offset;

    // Calculate group and cell sizes for diagonal element detection
    uint32_t group_size = data_num / cell_num;    // Elements per cell (should equal cell_buf_num)
    uint32_t cell_size = group_size / cell_num;   // Size of each cell's sub-block

    // Process all elements in this thread's section
    for (uint32_t i = 0; i < section_size; i++)
    {
        // Calculate absolute offset of current element
        uint32_t total_offset = section_offset + i;

        // Bounds check: skip if beyond total data size
        if (total_offset >= data_num)
        {
            continue;
        }

        // Determine if this element is on the "diagonal" (UE belongs to this cell)
        // Logic: total_offset / group_size gives cell index
        //        (total_offset % group_size) / cell_size gives UE's cell index
        //        If both match, this UE belongs to this cell -> set to 1
        if (total_offset / group_size == (total_offset % group_size) / cell_size)
        {
            *(group_data + total_offset) = 1;  // Set diagonal element (UE associated with cell)
        }
        else
        {
            *(group_data + total_offset) = 0;  // Set off-diagonal element (UE not associated)
        }
    }
}

/**
 * CUDA device function to copy per-cell buffer data to group buffer
 * @param group_data - Destination pointer in group buffer (GPU memory)
 * @param cell_descs - Array of per-cell descriptor structures containing source pointers (GPU memory)
 * @param offset - Offset within cell_desc_t.offsets to locate source buffer
 * @param data_num - Total number of elements to copy across all cells
 * @param cell_num - Number of cells
 *
 * This template function copies data from per-cell buffers (scattered memory layout) to a
 * contiguous group buffer (interleaved layout). Each thread is assigned to one cell and
 * copies a section of that cell's data.
 *
 * Memory layout transformation:
 *   Source (per-cell): cell0[data0...dataN], cell1[data0...dataN], ...
 *   Destination (group): [cell0_data0, cell1_data0, ..., cell0_data1, cell1_data1, ...]
 *
 * The offset parameter selects which buffer type to copy (e.g., prgMsk, wbSinr, avgRates)
 * by indexing into the cell_desc_t.offsets structure.
 */
template <typename T>
static __device__ void gpu_copy_element(T *group_data, cell_desc_t *cell_descs, uint32_t offset, uint32_t data_num, uint32_t cell_num)
{
    // Calculate global thread ID and assign to cell
    uint32_t total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cell_id = total_thread_id % cell_num;

    // Get grid dimensions
    uint32_t numBlocks = gridDim.x;
    uint32_t threadsPerBlock = blockDim.x;

    // Calculate per-cell buffer size
    uint32_t cell_buf_num = data_num / cell_num;

    // Calculate work distribution: divide each cell's data into sections
    uint32_t total_threads = numBlocks * threadsPerBlock;
    uint32_t threads_per_cell = total_threads / cell_num;
    uint32_t section_id = total_thread_id / cell_num;
    uint32_t section_size = (cell_buf_num + threads_per_cell - 1) / threads_per_cell;  // Round up division

    // Debug output showing thread assignment
    // printf("%s %02u-%02u: data_num=%u cell_buf_num=%u cell_num %u-%u section %u-%u section_size=%u\n", __func__, blockIdx.x, threadIdx.x,
    //     data_num, cell_buf_num, cell_num, cell_id, threads_per_cell, section_id, section_size);

    // Calculate section offset within cell's buffer
    uint32_t cell_section_offset = section_id * section_size;

    // Get source buffer offset from cell descriptor
    // offset parameter selects which buffer (e.g., req_offset(wbSinr))
    // cell_descs[cell_id].offsets is a structure with offsets to various buffers
    uint32_t src_home_offset = *reinterpret_cast<uint32_t *>((reinterpret_cast<uint8_t *>(&cell_descs[cell_id].offsets) + offset));

    // Calculate source base pointer: cell's home buffer + buffer-specific offset + section offset
    T *src_base = reinterpret_cast<T *>(cell_descs[cell_id].home + src_home_offset) + cell_section_offset;

    // Calculate destination base pointer: group buffer + cell's portion + section offset
    T *dst_base = group_data + cell_buf_num * cell_id + cell_section_offset;

    // Copy section_size elements from source to destination
    for (uint32_t i = 0; i < section_size; i++)
    {
        // Bounds check: only copy if within cell's buffer bounds
        if (cell_section_offset + i < cell_buf_num)
        {
            *(dst_base + i) = *(src_base + i);  // Perform element copy
        }
        // Commented debug output for skipped elements (out of bounds)
        // else
        // {
        //     printf("%s %02u-%02u: data_num=%u cell_buf_num=%u src_home_offset=%u cell_num %u-%u section %u-%u - offset: %u+%u=%u skip\n", __func__, blockIdx.x, threadIdx.x,
        //         data_num, cell_buf_num, src_home_offset, cell_num, cell_id, threads_per_cell, section_id, cell_section_offset, i, cell_section_offset + i);
        // }
    }
}

/**
 * CUDA device function to copy estimated channel matrix (estH_fr) from per-cell to group buffer
 * @param task_info - Task information structure containing group parameters (GPU memory)
 * @param cell_descs - Array of per-cell descriptors with source buffer pointers (GPU memory)
 * @param offset - Offset to estH_fr buffer in cell descriptor
 * @param cell_num - Number of cells
 *
 * This function handles the special case of copying channel estimate matrices which have
 * complex structure: [nPrbGrp][nCell][nUe * nBsAnt * nUeAnt] complex values.
 *
 * Source layout (per-cell):
 *   Each cell has: [nPrbGrp][nUe * nBsAnt * nUeAnt] cuComplex values
 *
 * Destination layout (group buffer):
 *   [prgId][cellId][nUe * nBsAnt * nUeAnt] cuComplex values
 *   PRB groups are interleaved across cells for efficient access during scheduling
 *
 * The function treats cuComplex as 2 floats (real, imag) for more efficient copying.
 */
static __device__ void gpu_copy_estH_fr(cumac_task_info_t *task_info, cell_desc_t *cell_descs, uint32_t offset, uint32_t cell_num)
{
    // Get reference to group parameters from task info
    struct cumac::cumacCellGrpPrms& grpPrms =  task_info->grpPrms;

    // Commented: original cuComplex pointer
    // cuComplex *group_data = grpPrms.estH_fr;

    // Reinterpret cuComplex* as float* for element-wise copying
    // Each cuComplex has 2 floats: real (x) and imaginary (y)
    float *group_data = reinterpret_cast<float *>(grpPrms.estH_fr);

    // Calculate size of channel matrix for one PRB group for one cell
    // nUe UEs × nBsAnt BS antennas × nUeAnt UE antennas = total complex channel coefficients
    uint32_t data_block = grpPrms.nUe * grpPrms.nBsAnt * grpPrms.nUeAnt;

    // Total number of complex values = PRB groups × cells × data_block
    // Note: data_num represents complex values, so float count is data_num * 2
    uint32_t data_num = data_block * grpPrms.nPrbGrp * cell_num;

    // Calculate thread ID and assign to cell
    uint32_t total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cell_id = total_thread_id % cell_num;

    // Get grid dimensions
    uint32_t numBlocks = gridDim.x;
    uint32_t threadsPerBlock = blockDim.x;

    // Calculate per-cell buffer size
    uint32_t cell_buf_num = data_num / cell_num;

    // Calculate work distribution sections
    uint32_t total_threads = numBlocks * threadsPerBlock;
    uint32_t threads_per_cell = total_threads / cell_num;
    uint32_t section_id = total_thread_id / cell_num;
    uint32_t section_size = (cell_buf_num + threads_per_cell - 1) / threads_per_cell;

    // Debug output
    // printf("%s %02u-%02u: data_num=%u cell_buf_num=%u cell_num %u-%u section %u-%u section_size=%u\n", __func__, blockIdx.x, threadIdx.x,
    //        data_num, cell_buf_num, cell_num, cell_id, threads_per_cell, section_id, section_size);

    // Get source buffer offset for estH_fr from cell descriptor
    uint32_t src_home_offset = *reinterpret_cast<uint32_t *>((reinterpret_cast<uint8_t *>(&cell_descs[cell_id].offsets) + offset));

    // Commented: original cuComplex pointer
    // cuComplex *src_base = reinterpret_cast<cuComplex *>(cell_descs[cell_id].home + src_home_offset);

    // Calculate source base as float pointer
    float *src_base = reinterpret_cast<float *>(cell_descs[cell_id].home + src_home_offset);

    // Commented: destination base calculation (not needed due to custom indexing below)
    // T *dst_base = group_data + cell_buf_num * cell_id + cell_section_offset;

    // Calculate section offset
    uint32_t cell_section_offset = section_id * section_size;

    // Process elements in this section
    for (uint32_t i = 0; i < section_size; i++)
    {
        // Calculate source offset (linear index in cell's buffer)
        uint32_t src_offset = cell_section_offset + i;

        // Bounds check
        if (src_offset < cell_buf_num)
        {
            // Determine which PRB group this element belongs to
            uint32_t prgId = src_offset / data_block;

            // Calculate destination offset with PRB-group interleaving:
            // dst = [prgId * nCell * data_block] + [cellId * data_block] + [offset_within_block]
            // This groups all cells' data for the same PRB together
            uint32_t dst_offset = prgId * cell_num * data_block + cell_id * data_block + src_offset % data_block;

            // Commented: cuComplex assignment
            // *(group_data + dst_offset) = *(src_base + src_offset);

            // Copy both real and imaginary parts (2 floats per cuComplex)
            *(group_data + dst_offset * 2) = *(src_base + src_offset * 2);          // Real part
            *(group_data + dst_offset * 2 + 1) = *(src_base + src_offset * 2 + 1);  // Imaginary part
        }
    }
}

#if 0  // Disabled code - alternative implementation of cuComplex copying
/**
 * Alternative CUDA device function for copying cuComplex data (DISABLED)
 * This version uses cuComplex type directly instead of float array
 * Currently disabled (#if 0) in favor of float-based implementation above
 */
static __device__ void gpu_copy_cuComplex(cuComplex *group_data, cell_desc_t *cell_descs, uint32_t offset, uint32_t data_num, uint32_t cell_num)
{
    // Calculate cell assignment from thread ID
    uint32_t cell_id = threadIdx.x % cell_num;

    // Get grid dimensions
    uint32_t numBlocks = gridDim.x;
    uint32_t threadsPerBlock = blockDim.x;

    // Per-cell buffer size
    uint32_t cell_buf_num = data_num / cell_num;

    // Work distribution calculation
    uint32_t section_num = numBlocks * threadsPerBlock / cell_num; // Number of sections per cell
    uint32_t section_id = (blockIdx.x * threadsPerBlock + threadIdx.x) / cell_num;  // This thread's section
    uint32_t section_size = (cell_buf_num + section_num - 1) / section_num;  // Elements per section

    // Debug output
    // printf("%s %02u-%02u: data_num=%u cell_buf_num=%u cell_num %u-%u section %u-%u\n", __func__, blockIdx.x, threadIdx.x,
    //        data_num, cell_buf_num, cell_num, cell_id, section_num, section_id);

    // Calculate section offset
    uint32_t cell_section_offset = section_id * section_size;

    // Get source buffer offset
    uint32_t src_home_offset = *reinterpret_cast<uint32_t *>((reinterpret_cast<uint8_t *>(&cell_descs[cell_id].offsets) + offset));

    // Calculate source and destination pointers
    cuComplex *src_base = reinterpret_cast<cuComplex *>(cell_descs[cell_id].home + src_home_offset) + cell_section_offset;
    cuComplex *dst_base = group_data + cell_buf_num * cell_id + cell_section_offset;

    // Copy section
    for (uint32_t i = 0; i < section_size; i++)
    {
        // Bounds check
        if (cell_section_offset + i < cell_buf_num)
        {
            // Commented: direct assignment
            // *(dst_base + i) = *(src_base + i);

            // Manual field copy (real and imaginary parts)
            cuComplex* src = src_base + i;
            cuComplex* dst = dst_base + i;
            dst->x = src->x;  // Copy real part
            dst->y = src->y;  // Copy imaginary part
        }
        // Debug output for skipped elements
        // else
        // {
        //     printf("%s %02u-%02u: data_num=%u cell_buf_num=%u src_home_offset=%u cell_num %u-%u section %u-%u - offset: %u+%u=%u skip\n", __func__, blockIdx.x, threadIdx.x,
        //         data_num, cell_buf_num, src_home_offset, cell_num, cell_id, section_num, section_id, cell_section_offset, i, cell_section_offset + i);
        // }
    }
}
#endif  // End of disabled code

/**
 * CUDA global kernel to copy all per-cell buffers to group buffer
 * @param task_info - Task information with group parameters and data sizes (GPU memory)
 * @param cell_descs - Array of per-cell descriptors with source buffer pointers (GPU memory)
 * @param task_bitmask - Bitmask indicating which tasks are enabled
 *
 * This is the main kernel that orchestrates copying all buffers from per-cell layout to
 * group buffer layout. It checks the task bitmask to determine which buffers need copying:
 *
 * Bit 0 (CUMAC_TASK_UE_SELECTION): Copy cellAssoc, cellAssocActUe, prgMsk, wbSinr, avgRatesActUe
 * Bit 1 (CUMAC_TASK_PRB_ALLOCATION): Copy estH_fr, postEqSinr, sinVal, detMat, prdMat
 * Bit 2 (CUMAC_TASK_LAYER_SELECTION): No buffers to copy
 * Bit 3 (CUMAC_TASK_MCS_SELECTION): Copy tbErrLastActUe
 * Bit 4 (CUMAC_TASK_PFM_SORT): Copy pfmCellInfo
 *
 * All device functions (gpu_memset_element, gpu_copy_element, gpu_copy_estH_fr) are
 * called from within this kernel, inheriting its thread grid configuration.
 */
static __global__ void gpu_copy_cell_bufs(cumac_task_info_t *task_info, cell_desc_t *cell_descs, uint32_t task_bitmask)
{
    // Get number of cells from task info
    uint32_t cell_num = task_info->grpPrms.nCell;

    // Commented: cell ID calculation (done inside device functions)
    // uint32_t cell_id = threadIdx.x % cell_num;

    // Commented: original memset calls (now replaced by gpu_memset_element device function)
    // CHECK_CUDA_ERR(cudaMemsetAsync(grpPrms->cellAssocActUe + (group_params.nActiveUe + req.nActiveUe) * cell_id, 1, req.nActiveUe, task->strm));
    // CHECK_CUDA_ERR(cudaMemsetAsync(grpPrms->cellAssoc + (group_params.numUeSchdPerCellTTI * group_params.nCell + group_params.numUeSchdPerCellTTI) * cell_id, 1, group_params.numUeSchdPerCellTTI, task->strm));

    // Commented debug outputs
    // struct cumac::cumacCellGrpPrms &grpPrms = task_info->grpPrms;
    // printf("%s %02u-%02u: nUe=%u nActiveUe=%u numUeSchdPerCellTTI=%u nCell=%u nPrbGrp=%u nBsAnt=%u nUeAnt=%u\n", __func__, blockIdx.x, threadIdx.x,
    //        grpPrms.nUe, grpPrms.nActiveUe, grpPrms.numUeSchdPerCellTTI, grpPrms.nCell, grpPrms.nPrbGrp, grpPrms.nBsAnt, grpPrms.nUeAnt);
    // printf("%s %02u-%02u: cell_num=%u prgMsk=%u wbSinr=%u avgRatesActUe=%u\n", __func__, blockIdx.x, threadIdx.x,
    //     cell_num, task_info->data_num.prgMsk * cell_num, task_info->data_num.wbSinr, task_info->data_num.avgRatesActUe);

    // Check if UE_SELECTION task is enabled (bit 0 of task_bitmask)
    if (task_bitmask & (0x1 << CUMAC_TASK_UE_SELECTION))
    {
        // Initialize cell association matrices with diagonal pattern (UEs associated with their serving cells)
        gpu_memset_element<uint8_t>(task_info->grpPrms.cellAssoc, cell_descs, task_info->data_num.cellAssoc, cell_num);
        gpu_memset_element<uint8_t>(task_info->grpPrms.cellAssocActUe, cell_descs, task_info->data_num.cellAssocActUe, cell_num);

        // Copy PRB group masks (pointer-to-pointer, first level is array of pointers)
        gpu_copy_element(*task_info->grpPrms.prgMsk, cell_descs, req_offset(prgMsk), task_info->data_num.prgMsk * cell_num, cell_num);

        // Copy wideband SINR values for UE selection
        gpu_copy_element(task_info->grpPrms.wbSinr, cell_descs, req_offset(wbSinr), task_info->data_num.wbSinr, cell_num);

        // Copy average rates for active UEs (used for proportional fair scheduling)
        gpu_copy_element(task_info->ueStatus.avgRatesActUe, cell_descs, req_offset(avgRatesActUe), task_info->data_num.avgRatesActUe, cell_num);
    }

    // Check if PRB_ALLOCATION task is enabled (bit 1 of task_bitmask)
    if (task_bitmask & (0x1 << CUMAC_TASK_PRB_ALLOCATION))
    {
        // Copy estimated channel frequency response (special handling for PRB interleaving)
        gpu_copy_estH_fr(task_info, cell_descs, req_offset(estH_fr), cell_num);

        // Copy post-equalization SINR values
        gpu_copy_element(task_info->grpPrms.postEqSinr, cell_descs, req_offset(postEqSinr), task_info->data_num.postEqSinr, cell_num);

        // Copy singular values from channel decomposition
        gpu_copy_element(task_info->grpPrms.sinVal, cell_descs, req_offset(sinVal), task_info->data_num.sinVal, cell_num);

        // Commented: old cuComplex element copy (replaced by float array copy below)
        // gpu_copy_element(task_info->grpPrms.detMat, cell_descs, req_offset(detMat), task_info->data_num.detMat, cell_num);
        // gpu_copy_element(task_info->grpPrms.prdMat, cell_descs, req_offset(prdMat), task_info->data_num.prdMat, cell_num);

        // Copy detection matrix (as float array: 2 floats per complex value)
        gpu_copy_element(reinterpret_cast<float*>(task_info->grpPrms.detMat), cell_descs, req_offset(detMat), task_info->data_num.detMat * 2, cell_num);

        // Copy precoding matrix (as float array: 2 floats per complex value)
        gpu_copy_element(reinterpret_cast<float*>(task_info->grpPrms.prdMat), cell_descs, req_offset(prdMat), task_info->data_num.prdMat * 2, cell_num);
    }

    // Check if LAYER_SELECTION task is enabled (bit 2 of task_bitmask)
    if (task_bitmask & (0x1 << CUMAC_TASK_LAYER_SELECTION))
    {
        // Nothing to do - layer selection uses outputs from previous tasks
    }

    // Check if MCS_SELECTION task is enabled (bit 3 of task_bitmask)
    if (task_bitmask & (0x1 << CUMAC_TASK_MCS_SELECTION))
    {
        // Copy transport block error status for active UEs (used for link adaptation)
        gpu_copy_element(task_info->ueStatus.tbErrLastActUe, cell_descs, req_offset(tbErrLastActUe), task_info->data_num.tbErrLastActUe, cell_num);
    }

    // Check if PFM_SORT task is enabled (bit 4 of task_bitmask)
    if (task_bitmask & (0x1 << CUMAC_TASK_PFM_SORT))
    {
        // Copy PFM (Proportional Fair Metric) cell info structures
        gpu_copy_element(task_info->pfmCellInfo, cell_descs, req_offset(pfmCellInfo), task_info->data_num.pfmCellInfo, cell_num);
    }
}

/**
 * Host function to launch kernel for copying per-cell buffers to group buffer
 * @param task - Pointer to cumac_task structure containing task info and CUDA stream
 * @param cuda_block_num - Number of CUDA thread blocks to launch
 * @return 0 on success
 *
 * This is the CPU-side wrapper that launches the gpu_copy_cell_bufs kernel.
 * It uses the task's CUDA stream for asynchronous execution and checks for errors.
 *
 * Kernel launch configuration:
 *   - Blocks: cuda_block_num (typically 16-32 for good GPU utilization)
 *   - Threads per block: N_THREAD_PER_BLOCK (32)
 *   - Shared memory: 0 (no shared memory used)
 *   - Stream: task->strm (for async operation)
 */
int cumac_copy_cell_to_group(cumac_task *task, uint32_t cuda_block_num)
{
    // Launch kernel with specified grid/block dimensions on task's stream
    // <<<blocks, threads, shared_mem, stream>>>
    gpu_copy_cell_bufs<<<cuda_block_num, N_THREAD_PER_BLOCK, 0, task->strm>>>(
        task->gpu_task_info,      // Task info structure on GPU
        task->gpu_cell_descs,     // Cell descriptors on GPU
        task->taskBitMask);       // Bitmask of enabled tasks

    // Check for kernel launch errors
    cudaError lastErr = cudaGetLastError();
    if(lastErr != cudaSuccess)
    {
        // Log error with SFN/slot for debugging
        NVLOGI_FMT(TAG, "SFN {}.{} {} line {}: {}",
            task->ss.u16.sfn,           // System Frame Number
            task->ss.u16.slot,          // Slot number
            __func__,                   // Function name
            __LINE__,                   // Line number
            cudaGetErrorString(lastErr)); // Error description
    }
    return 0;
}

/**
 * Get CUDA device ID (checks if CUDA-capable GPU is available)
 * @return 0 if CUDA device found, -1 if no device or error
 *
 * This function queries the number of CUDA-capable GPUs in the system.
 * Used during initialization to verify GPU availability before allocating resources.
 */
int get_cuda_device_id(void)
{
    int num;  // Number of CUDA devices

    // Query number of CUDA-capable devices
    cudaError_t err = cudaGetDeviceCount (&num);

    // Log result (NVLOGC_FMT is configuration/startup log level)
    NVLOGC_FMT(TAG, "{}: err={} num={}", __func__, +err, num);

    // Return 0 if at least one device found, -1 otherwise
    if (err == cudaSuccess && num > 0)
    {
        return 0;  // Success: CUDA device available
    }
    else
    {
        return -1;  // Error: no CUDA device or query failed
    }
}

/**
 * Host function to launch avgRates copy kernel
 * @param task - Pointer to cumac_task structure
 * @param cuda_block_num - Number of CUDA thread blocks
 * @return 0 on success, -1 if task is null
 *
 * Copies average rate values from active UE array to scheduled UE positions.
 * This remapping is necessary because avgRatesActUe is indexed by active UE ID,
 * but the scheduler works with scheduled UE positions determined by UE selection.
 *
 * Called during PRB_ALLOCATION task after UE selection completes.
 */
int cumac_copy_avgRates(cumac_task* task, uint32_t cuda_block_num)
{
    // Validate task pointer
    if (task == nullptr)
    {
        return -1;
    }

    // Get pointers to GPU buffers from task structure
    uint16_t *setSchdUePerCellTTI = task->schdSol.setSchdUePerCellTTI;  // Scheduled UE IDs (GPU)
    float *avgRates = task->ueStatus.avgRates;                           // Destination array (GPU)
    float *avgRatesActUe = task->ueStatus.avgRatesActUe;                 // Source array (GPU)
    uint32_t number = task->data_num.setSchdUePerCellTTI;                // Number of scheduled UEs

    // Launch kernel on task's CUDA stream
    gpu_copy_avgRates<<<cuda_block_num, N_THREAD_PER_BLOCK, 0, task->strm>>>(
        avgRatesActUe,           // Source: average rates indexed by active UE ID
        avgRates,                // Destination: average rates indexed by scheduled position
        setSchdUePerCellTTI,     // Mapping: scheduled position -> active UE ID
        number);                 // Number of elements to copy

    return 0;
}


/**
 * Host function to launch tbErrLast copy kernel
 * @param task - Pointer to cumac_task structure
 * @param cuda_block_num - Number of CUDA thread blocks
 * @return 0 on success, -1 if task is null
 *
 * Copies transport block error status from active UE array to scheduled UE positions.
 * Similar to cumac_copy_avgRates, this remaps tbErrLastActUe (indexed by active UE ID)
 * to tbErrLast (indexed by scheduled position) for MCS selection.
 *
 * Called during MCS_SELECTION task after UE selection completes.
 */
int cumac_copy_tbErrLast(cumac_task* task, uint32_t cuda_block_num)
{
    // Validate task pointer
    if (task == nullptr)
    {
        return -1;
    }

    // Get pointers to GPU buffers from task structure
    uint16_t *setSchdUePerCellTTI = task->schdSol.setSchdUePerCellTTI;  // Scheduled UE IDs (GPU)
    int8_t *tbErrLast = task->ueStatus.tbErrLast;                        // Destination array (GPU)
    int8_t *tbErrLastActUe = task->ueStatus.tbErrLastActUe;              // Source array (GPU)
    uint32_t number = task->data_num.setSchdUePerCellTTI;                // Number of scheduled UEs

    // Launch kernel on task's CUDA stream
    gpu_copy_tbErrLast<<<cuda_block_num, N_THREAD_PER_BLOCK, 0, task->strm>>>(
        tbErrLastActUe,          // Source: TB error status indexed by active UE ID
        tbErrLast,               // Destination: TB error status indexed by scheduled position
        setSchdUePerCellTTI,     // Mapping: scheduled position -> active UE ID
        number);                 // Number of elements to copy

    return 0;
}
