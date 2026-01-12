/* // line 1
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved. // line 2
 * SPDX-License-Identifier: Apache-2.0 // line 3
 * // line 4
 * Licensed under the Apache License, Version 2.0 (the "License"); // line 5
 * you may not use this file except in compliance with the License. // line 6
 * You may obtain a copy of the License at // line 7
 * // line 8
 * http://www.apache.org/licenses/LICENSE-2.0 // line 9
 * // line 10
 * Unless required by applicable law or agreed to in writing, software // line 11
 * distributed under the License is distributed on an "AS IS" BASIS, // line 12
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. // line 13
 * See the License for the specific language governing permissions and // line 14
 * limitations under the License. // line 15
 */ // line 16
// line 17
#if !defined(CHANNEL_EQ_HPP_INCLUDED_) // line 18
#define CHANNEL_EQ_HPP_INCLUDED_ // line 19
// line 20
#include "tensor_desc.hpp" // line 21
#include <vector> // line 22
#include <unordered_map> // line 23
// line 24
// Implementation of the channel equalizer interface exposed as an opaque data type to abstract out implementation // line 25
// details (channel equalizer C++ class). The channel equalizer is implemented as a C++ class which inherits // line 26
// from this interface structure defiend as an empty shell (opaque type is a struct since the interface is C // line 27
// compatible). Pointer to the opaque type is also exposed in the interface as a handle to the underlying // line 28
// implementation // line 29
struct cuphyPuschRxChEq // line 30
{}; // line 31
// line 32
namespace channel_eq // line 33
{ // line 34
// line 35
// By choosing return value of getThreadsPerFreqBin() to be a divisor of 32, // line 36
// we ensure each frequency-bin group fits entirely within a single warp, preventing any bin from being split across warps. // line 37
// (otherwise we'd need to use __syncthreads() instead of __syncwarp() in eqMmseIrcCoefCompLowMimoKernel()) // line 38
template <uint32_t N_BS_ANTS, uint32_t N_LAYERS> // line 39
constexpr uint32_t getThreadsPerFreqBin() // line 40
{ // line 41
    constexpr uint32_t need = std::max(N_BS_ANTS * N_LAYERS, N_BS_ANTS + N_LAYERS); // line 42
    if constexpr (need <= 1)  return 1; // line 43
    else if constexpr (need <= 2)  return 2; // line 44
    else if constexpr (need <= 4)  return 4; // line 45
    else if constexpr (need <= 8)  return 8; // line 46
    else if constexpr (need <= 16) return 16; // line 47
    else return 32; // line 48
} // line 49
// line 50
// QAM levels // line 51
enum class QAM_t : uint8_t // line 52
{ // line 53
    QAM_4   = CUPHY_QAM_4, // line 54
    QAM_16  = CUPHY_QAM_16, // line 55
    QAM_64  = CUPHY_QAM_64, // line 56
    QAM_256 = CUPHY_QAM_256 // line 57
}; // line 58
// line 59
// Tensor parameters needed to access Channel estimator input/output tensors // line 60
template <size_t NDim> // line 61
struct puschRxChEqTensorPrm // line 62
{ // line 63
    void* pAddr; // line 64
    int   strides[NDim]; // line 65
}; // line 66
template <size_t NDim> // line 67
using puschRxChEqTensorPrm_t = puschRxChEqTensorPrm<NDim>; // line 68
// line 69
// Channel estimator static descriptor // line 70
typedef struct _puschRxChEqStatDescr // line 71
{ // line 72
    cudaTextureObject_t demapper_tex; // line 73
    // If enableDebugEqOutput is non-zero, write the post-eq output to tInfoDataEq // line 74
    uint8_t enableDebugEqOutput; // line 75
} puschRxChEqStatDescr_t; // line 76
// line 77
typedef struct _puschRxChEqIdftStatDescr // line 78
{ // line 79
    cuphyTensorInfo2_t tInfoDftBluesteinWorkspaceTime; // line 80
    cuphyTensorInfo2_t tInfoDftBluesteinWorkspaceFreq; // line 81
} puschRxChEqIdftStatDescr_t; // line 82
// line 83
// Channel estimator dynamic descriptor // line 84
typedef struct _puschRxChEqCoefCompDynDescr // line 85
{ // line 86
    uint8_t                  chEqTimeInstIdx; // Time domain instance of channel estimation // line 87
    uint32_t                 hetCfgUeGrpMap[MAX_N_USER_GROUPS_SUPPORTED]; // Mapping of Heterogenous config to UE group // line 88
    cuphyPuschRxUeGrpPrms_t* pDrvdUeGrpPrms; // line 89
} puschRxChEqCoefCompDynDescr_t; // line 90
// line 91
typedef struct _puschRxChEqSoftDemapDynDescr // line 92
{ // line 93
    uint32_t                 hetCfgUeGrpMap[MAX_N_USER_GROUPS_SUPPORTED]; // Mapping of Heterogenous config to UE group // line 94
    cuphyPuschRxUeGrpPrms_t* pDrvdUeGrpPrms; // line 95
} puschRxChEqSoftDemapDynDescr_t; // line 96
// line 97
// Channel estimator kernel arguments (supplied via descriptors) // line 98
typedef struct _puschRxChEqCoefCompKernelArgs // line 99
{ // line 100
    // puschRxDescrs_t const* pPuschRxDescrs; // line 101
    puschRxChEqStatDescr_t*        pStatDescr; // pointer to an array of static descriptors (1 to CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG) // line 102
    puschRxChEqCoefCompDynDescr_t* pDynDescr;  // pointer to an array of CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG dynamic descriptors // line 103
} puschRxChEqCoefCompKernelArgs_t; // line 104
// line 105
typedef struct _puschRxChEqSoftDemapKernelArgs // line 106
{ // line 107
    // puschRxDescrs_t const* pPuschRxDescrs; // line 108
    puschRxChEqStatDescr_t*         pStatDescr; // pointer to an array of static descriptors (1 to CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG) // line 109
    puschRxChEqSoftDemapDynDescr_t* pDynDescr;  // pointer to an array of CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG dynamic descriptors // line 110
} puschRxChEqSoftDemapKernelArgs_t; // line 111
// line 112
typedef struct _puschRxChEqSoftDemapIdftKernelArgs // line 113
{ // line 114
    // puschRxDescrs_t const* pPuschRxDescrs; // line 115
    puschRxChEqStatDescr_t*         pStatDescr; // pointer to an array of static descriptors (1 to CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG) // line 116
    puschRxChEqSoftDemapDynDescr_t* pDynDescr;  // pointer to an array of CUPHY_PUSCH_RX_CH_EQ_N_HOM_CFG dynamic descriptors // line 117
    puschRxChEqIdftStatDescr_t*     pIdftStatDescr; // line 118
} puschRxChEqSoftDemapIdftKernelArgs_t; // line 119
// line 120
// Forward declaration for launch parameters // line 121
using puschRxChEqCoefCompDynDescrVec_t    = std::array<puschRxChEqCoefCompDynDescr_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 122
using puschRxChEqCoefCompStrmVec_t        = std::array<cudaStream_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 123
// line 124
using puschRxChEqSoftDemapDynDescrVec_t    = std::array<puschRxChEqSoftDemapDynDescr_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 125
using puschRxChEqSoftDemapStrmVec_t        = std::array<cudaStream_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 126
// line 127
using puschRxChEqCoefCompKernelArgsArr_t      = std::array<puschRxChEqCoefCompKernelArgs_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 128
using puschRxChEqSoftDemapKernelArgsArr_t     = std::array<puschRxChEqSoftDemapKernelArgs_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 129
using puschRxChEqSoftDemapIdftKernelArgsArr_t = std::array<puschRxChEqSoftDemapIdftKernelArgs_t, CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS>; // line 130
// line 131
// Class implementation of the channel equalization component // line 132
class puschRxChEq : public cuphyPuschRxChEq { // line 133
public: // line 134
    puschRxChEq() // line 135
    { // line 136
        // reserve in unordered map only works for hash buckets, not nodes (key/values pairs) // line 137
        // FixMe a custom allocator could be used to preallocate and help to avoid dyn mem alloc at runtime // line 138
        m_chEqCoefCompHashTable.reserve(MAX_N_USER_GROUPS_SUPPORTED); // line 139
        m_chEqSoftDmpHashTable.reserve(MAX_N_USER_GROUPS_SUPPORTED); // line 140
    } // line 141
    ~puschRxChEq()                  = default; // line 142
    puschRxChEq(puschRxChEq const&) = delete; // line 143
    puschRxChEq& operator=(puschRxChEq const&) = delete; // line 144
// line 145
    // initialize channel equalizer object and static component descriptor // line 146
    cuphyStatus_t init(cuphyContext_t          ctx, // line 147
                       cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceTime, // line 148
                       cuphyTensorInfo2_t&     tInfoDftBluesteinWorkspaceFreq, // line 149
                       uint                    cudaDeviceArch, // line 150
                       uint8_t                 enableDftSOfdm, // line 151
                       uint8_t                 enableDebugEqOutput, // line 152
                       bool                    enableCpuToGpuDescrAsyncCpy, // line 153
                       void **                 ppStatDescrCpu, // line 154
                       void **                 ppStatDescrGpu, // line 155
                       void **                 ppIdftStatDescrCpu, // line 156
                       void **                 ppIdftStatDescrGpu, // line 157
                       cudaStream_t            strm); // line 158
// line 159
    // setup object state and dynamic component descriptor in prepration towards execution // line 160
    // @todo: replace with new API structures once integrated // line 161
    cuphyStatus_t setupCoefCompute(cuphyPuschRxUeGrpPrms_t*          pDrvdUeGrpPrmsCpu, // line 162
                                   cuphyPuschRxUeGrpPrms_t*          pDrvdUeGrpPrmsGpu, // line 163
                                   uint16_t                          nUeGrps, // line 164
                                   uint16_t                          nMaxPrb, // line 165
                                   uint8_t                           enableCfoCorrection, // line 166
                                   uint8_t                           enablePuschTdi, // line 167
                                   bool                              enableCpuToGpuDescrAsyncCpy, // line 168
                                   void**                            ppDynDescrsCpu, // line 169
                                   void**                            ppDynDescrsGpu, // line 170
                                   cuphyPuschRxChEqLaunchCfgs_t*     pLaunchCfgs, // line 171
                                   cudaStream_t                      strm); // line 172
// line 173
    cuphyStatus_t setupSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 174
                                 cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 175
                                 uint16_t                           nUeGrps, // line 176
                                 uint16_t                           nMaxPrb,                         // line 177
                                 uint8_t                            enableCfoCorrection, // line 178
                                 uint8_t                            enablePuschTdi, // line 179
                                 uint16_t                           symbolBitmask, // line 180
                                 bool                               enableCpuToGpuDescrAsyncCpy, // line 181
                                 puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 182
                                 void*                              pDynDescrsGpu, // line 183
                                 cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 184
                                 cudaStream_t                       strm); // line 185
// line 186
    cuphyStatus_t setupSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 187
                                     cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 188
                                     uint16_t                           nUeGrps, // line 189
                                     uint16_t                           nMaxPrb,  // line 190
                                     uint                               cudaDeviceArch,                           // line 191
                                     uint8_t                            enableCfoCorrection, // line 192
                                     uint8_t                            enablePuschTdi, // line 193
                                     uint16_t                           symbolBitmask, // line 194
                                     bool                               enableCpuToGpuDescrAsyncCpy, // line 195
                                     puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 196
                                     void*                              pDynDescrsGpu, // line 197
                                     cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 198
                                     cudaStream_t                       strm); // line 199
// line 200
    cuphyStatus_t setupSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsCpu, // line 201
                                         cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrmsGpu, // line 202
                                         uint16_t                           nUeGrps, // line 203
                                         uint16_t                           nMaxPrb,                         // line 204
                                         uint8_t                            enableCfoCorrection, // line 205
                                         uint8_t                            enablePuschTdi, // line 206
                                         uint16_t                           symbolBitmask, // line 207
                                         bool                               enableCpuToGpuDescrAsyncCpy, // line 208
                                         puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu, // line 209
                                         void*                              pDynDescrsGpu, // line 210
                                         cuphyPuschRxChEqLaunchCfgs_t*      pLaunchCfgs, // line 211
                                         cudaStream_t                       strm); // line 212
// line 213
    static void getDescrInfo(size_t& statDescrSizeBytes, // line 214
                             size_t& statDescrAlignBytes, // line 215
                             size_t& idftStatDescrSizeBytes, // line 216
                             size_t& idftStatDescrAlignBytes, // line 217
                             size_t& coefCompDynDescrSizeBytes, // line 218
                             size_t& coefCompDynDescrAlignBytes, // line 219
                             size_t& softDemapDynDescrSizeBytes, // line 220
                             size_t& softDemapDynDescrAlignBytes); // line 221
// line 222
private: // line 223
    cuphyStatus_t batchEqCoefComp(uint32_t                           chEqInstIdx, // line 224
                         cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 225
                         uint16_t                           nUeGrps, // line 226
                         uint32_t&                          nHetCfgs, // line 227
                         puschRxChEqCoefCompDynDescrVec_t&  dynDescrVecCpu); // line 228
// line 229
    void coefCompKernelSelectL1(uint16_t                     nBSAnts, // line 230
                                uint8_t                      nLayers, // line 231
                                uint16_t                     nPrb, // line 232
                                uint16_t                     nUeGrps, // line 233
                                cuphyDataType_t              hEstType, // line 234
                                cuphyDataType_t              coefType, // line 235
                                cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 236
// line 237
    template <typename TStorageIn, typename TStorageOut, typename TCompute> // line 238
    void coefCompKernelSelectL0(uint16_t                     nBSAnts, // line 239
                                uint8_t                      nLayers, // line 240
                                uint16_t                     nPrb, // line 241
                                uint16_t                     nUeGrps, // line 242
                                cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 243
// line 244
    template <typename TStorageIn, typename TStorageOut, typename TCompute, uint32_t N_BS_ANTS, uint32_t N_LAYERS> // line 245
    void eqMmseCoefCompMassiveMimo(uint16_t                     nPrb, // line 246
                                   uint16_t                     nUeGrps, // line 247
                                   cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 248
// line 249
  template <uint32_t N_LAYERS, uint32_t N_THRD_BLK_TONES, uint32_t N_TONES_PER_ITER> // line 250
    void coefCompMassiveMimoKernelLaunchGeo(uint16_t nPrb, // line 251
                                            uint16_t nUeGrps, // line 252
                                            dim3&    gridDim, // line 253
                                            dim3&    blockDim); // line 254
// line 255
    template <typename TStorageIn, typename TStorageOut, typename TCompute, uint32_t N_BS_ANTS, uint32_t N_LAYERS> // line 256
    void eqMmseCoefCompHighMimo(uint16_t                     nPrb, // line 257
                                uint16_t                     nUeGrps, // line 258
                                cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 259
// line 260
    template <uint32_t N_THRD_BLK_PER_PRB, uint32_t N_TONES_PER_ITER, uint32_t N_THRDS_PER_TONE> // line 261
    void coefCompHighMimoKernelLaunchGeo(uint16_t nPrb, // line 262
                                         uint16_t nUeGrps, // line 263
                                         dim3&    gridDim, // line 264
                                         dim3&    blockDim); // line 265
// line 266
    template <typename TStorageIn, typename TStorageOut, typename TCompute, uint32_t N_BS_ANTS, uint32_t N_LAYERS> // line 267
    void eqMmseCoefCompLowMimo(uint16_t                     nPrb, // line 268
                               uint16_t                     nUeGrps, // line 269
                               cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 270
// line 271
    template <uint32_t N_BS_ANTS, uint32_t N_LAYERS, uint32_t N_FREQ_BINS_PER_ITER> // line 272
    void coefCompLowMimoKernelLaunchGeo(uint16_t nPrb, // line 273
                                        uint16_t nUeGrps, // line 274
                                        dim3&    gridDim, // line 275
                                        dim3&    blockDim); // line 276
// line 277
    cuphyStatus_t batchEqSoftDemap(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 278
                                   uint16_t                           nUeGrps, // line 279
                                   uint16_t                           symbolBitmask, // line 280
                                   uint32_t&                          nHetCfgs, // line 281
                                   puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu); // line 282
// line 283
    cuphyStatus_t batchEqSoftDemapIdft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 284
                                       uint16_t                           nUeGrps, // line 285
                                       uint16_t                           symbolBitmask, // line 286
                                       uint                               cudaDeviceArch,    // line 287
                                       uint32_t&                          nHetCfgs, // line 288
                                       puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu); // line 289
// line 290
    cuphyStatus_t batchEqSoftDemapAfterDft(cuphyPuschRxUeGrpPrms_t*           pDrvdUeGrpPrms, // line 291
                                           uint16_t                           nUeGrps, // line 292
                                           uint16_t                           symbolBitmask, // line 293
                                           uint32_t&                          nHetCfgs, // line 294
                                           puschRxChEqSoftDemapDynDescrVec_t& dynDescrVecCpu); // line 295
// line 296
    void softDemapKernelSelectL1(uint16_t                     nBSAnts, // line 297
                                 uint8_t                      nLayers, // line 298
                                 uint8_t                      Nd, // line 299
                                 uint16_t                     nPrb, // line 300
                                 uint16_t                     nUeGrps, // line 301
                                 uint16_t                     symbolBitmask, // line 302
                                 cuphyDataType_t              coefType, // line 303
                                 cuphyDataType_t              dataRxType, // line 304
                                 cuphyDataType_t              llrType, // line 305
                                 cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 306
// line 307
    void softDemapIdftKernelSelectL1(uint8_t                      Nd, // line 308
                                     uint16_t                     nPrb, // line 309
                                     uint16_t                     nUeGrps, // line 310
                                     uint16_t                     symbolBitmask, // line 311
                                     uint                         cudaDeviceArch,    // line 312
                                     cuphyDataType_t              coefType, // line 313
                                     cuphyDataType_t              dataRxType, // line 314
                                     cuphyDataType_t              llrType, // line 315
                                     cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 316
// line 317
    void softDemapAfterDftKernelSelectL1(uint16_t                     nBSAnts, // line 318
                                         uint8_t                      nLayers, // line 319
                                         uint8_t                      Nd, // line 320
                                         uint16_t                     nPrb, // line 321
                                         uint16_t                     nUeGrps, // line 322
                                         uint16_t                     symbolBitmask, // line 323
                                         cuphyDataType_t              coefType, // line 324
                                         cuphyDataType_t              dataRxType, // line 325
                                         cuphyDataType_t              llrType, // line 326
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 327
// line 328
    template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 329
    void softDemapKernelSelectL0(uint16_t                     nBSAnts, // line 330
                                 uint8_t                      nLayers, // line 331
                                 uint8_t                      Nd, // line 332
                                 uint16_t                     Nprb, // line 333
                                 uint16_t                     nUeGrps, // line 334
                                 uint16_t                     symbolBitmask, // line 335
                                 cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 336
// line 337
    template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 338
    void softDemapIdftKernelSelectL0(uint8_t                      Nd, // line 339
                                     uint16_t                     Nprb, // line 340
                                     uint16_t                     nUeGrps, // line 341
                                     uint16_t                     symbolBitmask, // line 342
                                     uint                         cudaDeviceArch,    // line 343
                                     cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 344
// line 345
    template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 346
    void softDemapAfterDftKernelSelectL0(uint16_t                     nBSAnts, // line 347
                                         uint8_t                      nLayers, // line 348
                                         uint8_t                      Nd, // line 349
                                         uint16_t                     Nprb, // line 350
                                         uint16_t                     nUeGrps, // line 351
                                         uint16_t                     symbolBitmask, // line 352
                                         cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 353
// line 354
    void softDemapKernelLaunchGeo(uint8_t  Nd, // line 355
                                  uint16_t nPrb, // line 356
                                  uint16_t nLayers, // line 357
                                  uint16_t nUeGrps, // line 358
                                  dim3&    gridDim, // line 359
                                  dim3&    blockDim); // line 360
// line 361
    template <uint32_t N_SYMBS_PER_THRD_BLK> // line 362
    void softDemapAfterDftKernelLaunchGeo(uint8_t  Nd, // line 363
                                  uint16_t nPrb, // line 364
                                  uint16_t nUeGrps, // line 365
                                  dim3&    gridDim, // line 366
                                  dim3&    blockDim); // line 367
// line 368
    template <uint32_t N_SYMBS_PER_THRD_BLK> // line 369
    void softDemapKernelLaunchGeo_64R(uint8_t  Nd, // line 370
                                                   uint16_t nPrb, // line 371
                                                   uint16_t nUeGrps, // line 372
                                                   dim3&    gridDim, // line 373
                                                   dim3&    blockDim); // line 374
// line 375
  template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute, uint32_t N_BS_ANTS> // line 376
    void eqMmseSoftDemap(uint8_t                      Nd, // line 377
                         uint16_t                     nPrb, // line 378
                         uint16_t                     nLayers, // line 379
                         uint16_t                     nUeGrps, // line 380
                         uint16_t                     symbolBitmask, // line 381
                         cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 382
// line 383
  template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute> // line 384
    void eqMmseSoftDemapIdft(uint8_t                      Nd, // line 385
                             uint16_t                     nPrb, // line 386
                             uint16_t                     nUeGrps, // line 387
                             uint16_t                     symbolBitmask, // line 388
                             uint                         cudaDeviceArch, // line 389
                             cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 390
// line 391
  template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute, uint32_t N_BS_ANTS, uint32_t N_SYMBS_PER_THRD_BLK> // line 392
    void eqMmseSoftDemapAfterDft(uint8_t                      Nd, // line 393
                                 uint16_t                     nPrb, // line 394
                                 uint16_t                     nUeGrps, // line 395
                                 uint16_t                     symbolBitmask, // line 396
                                 cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 397
// line 398
  template <typename TStorageIn, typename TDataRx, typename TStorageOut, typename TCompute, uint32_t N_LAYERS, uint32_t N_SYMBS_PER_THRD_BLK> // line 399
    void eqMmseSoftDemap_64R(uint8_t                      Nd, // line 400
                         uint16_t                     nPrb, // line 401
                         uint16_t                     nUeGrps, // line 402
                         cuphyPuschRxChEqLaunchCfg_t& launchCfg); // line 403
// line 404
    // class state modifed by setup saved in data member // line 405
    puschRxChEqCoefCompKernelArgsArr_t  m_coefCompKernelArgsArr[CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ]; // line 406
    puschRxChEqSoftDemapKernelArgsArr_t m_softDemapKernelArgsArr[2], m_softDemapAfterDftKernelArgsArr[2]; // line 407
    puschRxChEqSoftDemapIdftKernelArgsArr_t m_softDemapIdftKernelArgsArr[2]; // line 408
// line 409
    // 1. nRxAnt: 16, nLayer: [1, 2, 4, 8, 16] : 5 templates // line 410
    // 2. nRxAnt:  8, nLayer: [1, 2, 4, 8]     : 4 templates  // line 411
    // 3. nRxAnt:  4, nLayer: [1, 2, 4]        : 3 templates // line 412
    // 4. nRxAnt:  2, nLayer: [1, 2]           : 2 templates // line 413
    // # of heterogenous configs needed for nRxAnt x nLayer combos = 14 templates // line 414
    // # of heterogenous configs needed for time                   =  4 templates // line 415
    // Max # of heterogenous configs needed = 14 * 4 = 56 but capping CUPHY_PUSCH_RX_CH_EQ_N_MAX_HET_CFGS to 8 // line 416
    // @todo: reduce the number of nRxAnt x nLayer and time-domain templates // line 417
// line 418
    typedef struct _puschRxChEqCoefCompHetCfg // line 419
    { // line 420
        CUfunction func; // line 421
        uint16_t   nMaxPrb; // Maximum number of PRBs across all UE groups corresponding to this heterogenous config // line 422
        uint16_t   nUeGrps; // Number of user groups corresponding to this heterogenous config // line 423
    } puschRxChEqCoefCompHetCfg_t; // line 424
// line 425
    using puschRxChEqCoefCompHetCfgVec_t = std::vector<puschRxChEqCoefCompHetCfg_t>; // line 426
    std::array<puschRxChEqCoefCompHetCfgVec_t, CUPHY_PUSCH_RX_MAX_N_TIME_CH_EQ> m_coefCompHetCfgsVecArr; // line 427
// line 428
    typedef struct _puschRxChEqSoftDemapHetCfg // line 429
    { // line 430
        CUfunction func; // line 431
        uint16_t   nMaxPrb;     // Maximum number of PRBs across all UE groups corresponding to this heterogenous config // line 432
        uint16_t   nMaxDataSym; // Maximum number of data symbols across all UE groups corresponding to this heterogenous config // line 433
        uint16_t   nMaxLayers;  // Maximum number of layers across all UE groups corresponding to this heterogenous config // line 434
        uint16_t   nUeGrps;     // Number of user groups corresponding to this heterogenous config // line 435
    } puschRxChEqSoftDemapHetCfg_t; // line 436
// line 437
    using puschRxChEqSoftDemapHetCfgVec_t = std::vector<puschRxChEqSoftDemapHetCfg_t>; // line 438
    std::array<puschRxChEqSoftDemapHetCfgVec_t, 2> m_softDemapHetCfgVec; // line 439
// line 440
    std::array<puschRxChEqSoftDemapHetCfgVec_t, 2> m_softDemapIdftHetCfgVec; // line 441
    std::array<puschRxChEqSoftDemapHetCfgVec_t, 2> m_softDemapAfterDftHetCfgVec; // line 442
// line 443
    struct puschRxChEqHash_t // line 444
    { // line 445
        std::size_t operator()(const std::tuple<int, int>& comb) const // line 446
        { // line 447
            // Combine hashes of three integer indices using XOR and multiplication // line 448
            return std::get<0>(comb) ^ (std::get<1>(comb) * 17); // line 449
        } // line 450
    }; // line 451
// line 452
    struct chEqHashVal // line 453
    { // line 454
        CUfunction func; // line 455
        int32_t    hetCfgIdx; // line 456
// line 457
        chEqHashVal() = default; // line 458
        chEqHashVal(CUfunction f, int32_t idx) // line 459
            : func(f), hetCfgIdx(idx) {}; // line 460
    }; // line 461
// line 462
    using chEqHashMap_t     = std::unordered_map<std::tuple<int, int>, chEqHashVal, puschRxChEqHash_t>; // line 463
    using softDemapperMap_t = std::unordered_map<int, chEqHashVal>; // line 464
// line 465
    // used in setup functions for coef comp and softdemp to check if a het config has been used previously // line 466
    chEqHashMap_t     m_chEqCoefCompHashTable; // line 467
    softDemapperMap_t m_chEqSoftDmpHashTable; // line 468
}; // line 469
// line 470
// line 471
} // namespace channel_eq // line 472
// line 473
#endif // !defined(CHANNEL_EQ_HPP_INCLUDED_) // line 474
