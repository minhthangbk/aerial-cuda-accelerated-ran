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

/**
 * @file cumac_cuda.hpp
 * @brief CUDA helper functions for cuMAC Control Plane
 *
 * This header declares CUDA-related helper functions used by cuMAC-CP for:
 * - GPU device detection and initialization
 * - Buffer copying operations between per-cell and group layouts
 * - Data remapping kernels for scheduler workflows
 *
 * All functions are implemented in cumac_cuda.cu (CUDA source file).
 */

// Include guard to prevent multiple inclusion
#ifndef _CUMAC_CUDA_H_
#define _CUMAC_CUDA_H_

// Include cumac_task.hpp for cumac_task structure definition
// This provides access to task buffers, CUDA stream, and configuration
#include "cumac_task.hpp"

/**
 * @brief Get CUDA device ID and verify GPU availability
 * @return 0 if CUDA-capable GPU found, -1 if no GPU or error
 *
 * Queries the system for CUDA-capable GPUs using cudaGetDeviceCount().
 * Called during initialization to ensure GPU resources are available before
 * allocating memory or creating CUDA contexts.
 *
 * Usage: Check return value before calling any GPU-dependent functions.
 */
int get_cuda_device_id(void);

/**
 * @brief Copy average rates from active UE array to scheduled UE positions
 * @param task - Pointer to cumac_task containing GPU buffers and CUDA stream
 * @param cuda_block_num - Number of thread blocks to launch (typically 16-32)
 * @return 0 on success, -1 if task pointer is null
 *
 * Launches gpu_copy_avgRates CUDA kernel to remap avgRatesActUe (indexed by
 * active UE ID) to avgRates (indexed by scheduled position). This is necessary
 * because UE selection produces a list of scheduled UE IDs, but subsequent
 * scheduler stages need data indexed by position in the scheduled list.
 *
 * Thread configuration: cuda_block_num blocks × 32 threads per block
 * Memory access: GPU-to-GPU copy on same device
 *
 * Called during PRB_ALLOCATION task after UE selection completes.
 */
int cumac_copy_avgRates(cumac_task* task, uint32_t cuda_block_num);

/**
 * @brief Copy transport block error status from active UE array to scheduled positions
 * @param task - Pointer to cumac_task containing GPU buffers and CUDA stream
 * @param cuda_block_num - Number of thread blocks to launch (typically 16-32)
 * @return 0 on success, -1 if task pointer is null
 *
 * Launches gpu_copy_tbErrLast CUDA kernel to remap tbErrLastActUe (indexed by
 * active UE ID) to tbErrLast (indexed by scheduled position). Transport block
 * error status is used for link adaptation and MCS selection based on HARQ
 * feedback from previous transmissions.
 *
 * Thread configuration: cuda_block_num blocks × 32 threads per block
 * Memory access: GPU-to-GPU copy of int8_t values
 *
 * Called during MCS_SELECTION task after UE selection completes.
 */
int cumac_copy_tbErrLast(cumac_task* task, uint32_t cuda_block_num);

/**
 * @brief Copy all per-cell buffers to contiguous group buffer layout
 * @param task - Pointer to cumac_task containing cell descriptors and task info
 * @param cuda_block_num - Number of thread blocks to launch (typically 16-32)
 * @return 0 on success
 *
 * Launches gpu_copy_cell_bufs CUDA kernel to transform data from per-cell
 * scattered layout to group buffer interleaved layout. This reorganization
 * enables more efficient GPU memory access patterns during scheduler execution.
 *
 * Buffers copied (based on task bitmask):
 * - UE_SELECTION: cellAssoc, cellAssocActUe, prgMsk, wbSinr, avgRatesActUe
 * - PRB_ALLOCATION: estH_fr, postEqSinr, sinVal, detMat, prdMat
 * - MCS_SELECTION: tbErrLastActUe
 * - PFM_SORT: pfmCellInfo
 *
 * Memory layout transformation:
 *   Per-cell: [cell0_data, cell1_data, cell2_data, ...]
 *   Group:    [cell0_elem0, cell1_elem0, ..., cell0_elem1, cell1_elem1, ...]
 *
 * Thread configuration: cuda_block_num blocks × 32 threads per block
 * Each thread is assigned to one cell and processes a section of that cell's data.
 *
 * Called during task setup phase when group_buf_enabled is true.
 */
int cumac_copy_cell_to_group(cumac_task* task, uint32_t cuda_block_num);

#endif /* _CUMAC_CUDA_H_ */
