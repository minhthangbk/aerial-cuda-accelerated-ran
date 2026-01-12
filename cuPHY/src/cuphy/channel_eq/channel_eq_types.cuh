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
#pragma once // line 18
// line 19
#include "cuComplex.h" // line 20
#include "cuda_fp16.h" // line 21
#include "cuphy_kernel_util.cuh" // line 22
// line 23
namespace channel_eq { // line 24
// line 25
//============================================================================= // line 26
// Constants and Configuration // line 27
//============================================================================= // line 28
// line 29
static constexpr uint32_t CUDA_MAX_N_THRDS_PER_BLK = 1024; // line 30
static constexpr uint32_t N_THREADS_PER_WARP = 32; // cudaDeviceProp::warpSize; // line 31
// line 32
// FP16 - largest normal number // line 33
static constexpr float LLR_LOW_LIM  = -65504.0f; // std::numeric_limits<__half>::lowest(); // line 34
static constexpr float LLR_HIGH_LIM =  65504.0f; // std::numeric_limits<__half>::max(); // line 35
// line 36
// Inverse of zero-forcing regularizer. Equivalent to diagonal MMSE with SNR = 10^(3.6) // line 37
static constexpr float INV_ZF_REGULARIZER = 3981.071705534973f; // line 38
// line 39
//============================================================================= // line 40
// Debug Functions // line 41
//============================================================================= // line 42
//#define CUPHY_DEBUG 1 // line 43
// line 44
#if CUPHY_DEBUG // line 45
__device__ float debug_LLR_get_elem(const float4& Llr, int idx) // line 46
{ // line 47
    switch(idx) // line 48
    { // line 49
    default: // line 50
    case 0: return Llr.x; // line 51
    case 1: return Llr.y; // line 52
    case 2: return Llr.z; // line 53
    case 3: return Llr.w; // line 54
    } // line 55
} // line 56
// line 57
__device__ float debug_LLR_get_elem(const float2& Llr, int idx) // line 58
{ // line 59
    cuphy_i::word_t w0, w1; // line 60
    w0.f32 = Llr.x; // line 61
    w1.f32 = Llr.y; // line 62
    switch(idx) // line 63
    { // line 64
    default: // line 65
    case 0: return __low2float(w0.f16x2); // line 66
    case 1: return __high2float(w0.f16x2); // line 67
    case 2: return __low2float(w1.f16x2); // line 68
    case 3: return __high2float(w1.f16x2); // line 69
    } // line 70
} // line 71
#endif // line 72
// line 73
//============================================================================= // line 74
// Tensor Reference Template // line 75
//============================================================================= // line 76
// line 77
template <typename TElem> // line 78
struct tensor_ref // line 79
{ // line 80
    TElem*     addr{}; // line 81
    const int32_t* strides{}; // line 82
// line 83
    CUDA_BOTH // line 84
    tensor_ref(void* pAddr, const int32_t* pStrides) : // line 85
        addr(static_cast<TElem*>(pAddr)), // line 86
        strides(pStrides) // line 87
    { // line 88
    } // line 89
// line 90
    CUDA_BOTH int offset(int i0) const // line 91
    { // line 92
        return (strides[0] * i0); // line 93
    } // line 94
// line 95
    CUDA_BOTH int offset(int i0, int i1) const // line 96
    { // line 97
        return (strides[0] * i0) + (strides[1] * i1); // line 98
    } // line 99
// line 100
    CUDA_BOTH int offset(int i0, int i1, int i2) const // line 101
    { // line 102
        return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2); // line 103
    }; // line 104
// line 105
    CUDA_BOTH int offset(int i0, int i1, int i2, int i3) const // line 106
    { // line 107
        return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2) + (strides[3] * i3); // line 108
    }; // line 109
// line 110
    CUDA_BOTH int offset(int i0, int i1, int i2, int i3, int i4) const // line 111
    { // line 112
        return (strides[0] * i0) + (strides[1] * i1) + (strides[2] * i2) + (strides[3] * i3) + (strides[4] * i4); // line 113
    }; // line 114
// line 115
    // clang-format off // line 116
    CUDA_BOTH TElem&       operator()(int i0)                                   { return *(addr + offset(i0));         } // line 117
    CUDA_BOTH TElem&       operator()(int i0, int i1)                           { return *(addr + offset(i0, i1));     } // line 118
    CUDA_BOTH TElem&       operator()(int i0, int i1, int i2)                   { return *(addr + offset(i0, i1, i2)); } // line 119
    CUDA_BOTH TElem&       operator()(int i0, int i1, int i2, int i3)           { return *(addr + offset(i0, i1, i2, i3)); } // line 120
    CUDA_BOTH TElem&       operator()(int i0, int i1, int i2, int i3, int i4)   { return *(addr + offset(i0, i1, i2, i3, i4)); } // line 121
// line 122
    CUDA_BOTH const TElem& operator()(int i0) const                                 { return *(addr + offset(i0));         } // line 123
    CUDA_BOTH const TElem& operator()(int i0, int i1) const                         { return *(addr + offset(i0, i1));     } // line 124
    CUDA_BOTH const TElem& operator()(int i0, int i1, int i2) const                 { return *(addr + offset(i0, i1, i2)); } // line 125
    CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3) const         { return *(addr + offset(i0, i1, i2, i3)); } // line 126
    CUDA_BOTH const TElem& operator()(int i0, int i1, int i2, int i3, int i4) const { return *(addr + offset(i0, i1, i2, i3, i4)); } // line 127
// line 128
    // clang-format on // line 129
}; // line 130
// line 131
//============================================================================= // line 132
// Block Templates  // line 133
//============================================================================= // line 134
// line 135
template <typename T, int M> // line 136
struct block_1D // line 137
{ // line 138
    T         data[M]{}; // line 139
    CUDA_BOTH T& operator()(int idx) { return data[idx]; } // line 140
}; // line 141
// line 142
template <typename T, int M, int N> // line 143
struct block_2D // line 144
{ // line 145
    T         data[M * N]{}; // line 146
    CUDA_BOTH T& operator()(int m, int n) { return data[(n * M) + m]; } // line 147
}; // line 148
// line 149
template <typename T, int L, int M, int N> // line 150
struct block_3D // line 151
{ // line 152
    T         data[L * M * N]{}; // line 153
    CUDA_BOTH T& operator()(int l, int m, int n) { return data[((n * M) + m) * L + l]; } // line 154
}; // line 155
// line 156
// Partial specialization of block_1D to use shared memory pointers // line 157
template <typename T, int M> // line 158
struct block_1D<T*, M> // line 159
{ // line 160
    CUDA_BOTH block_1D(T* pData) : // line 161
        m_pData(pData) {}; // static_assert(std::is_pointer<T>::value, "Must be a pointer type") // line 162
    block_1D()                    = delete; // line 163
    block_1D(block_1D const& blk) = delete; // line 164
    CUDA_BOTH block_1D& operator  =(block_1D const& block) { m_pData = block.m_pData; }; // line 165
    ~block_1D()                   = default; // line 166
// line 167
    CUDA_BOTH T&               operator()(int idx) { return m_pData[idx]; } // line 168
    static constexpr CUDA_BOTH size_t num_elem() { return M; } // line 169
// line 170
private: // line 171
    T* m_pData = nullptr; // line 172
}; // line 173
// line 174
// Partial specialization of block_2D to use shared memory pointers // line 175
template <typename T, int M, int N> // line 176
struct block_2D<T*, M, N> // line 177
{ // line 178
    CUDA_BOTH block_2D(T* pData) : // line 179
        m_pData(pData){}; // line 180
    block_2D()                    = delete; // line 181
    block_2D(block_2D const& blk) = delete; // line 182
    CUDA_BOTH block_2D& operator  =(block_2D const& block) { m_pData = block.m_pData; }; // line 183
    ~block_2D()                   = default; // line 184
// line 185
    CUDA_BOTH T&               operator()(int m, int n) { return m_pData[(n * M) + m]; } // line 186
    static constexpr CUDA_BOTH size_t num_elem() { return M * N; } // line 187
// line 188
private: // line 189
    T* m_pData = nullptr; // line 190
}; // line 191
// line 192
// Partial specialization of block_3D to use shared memory pointers // line 193
template <typename T, int L, int M, int N> // line 194
struct block_3D<T*, L, M, N> // line 195
{ // line 196
    CUDA_BOTH block_3D(T* pData) : // line 197
        m_pData(pData){}; // line 198
    block_3D()                    = delete; // line 199
    block_3D(block_3D const& blk) = delete; // line 200
    CUDA_BOTH block_3D& operator  =(block_3D const& block) { m_pData = block.m_pData; }; // line 201
    ~block_3D()                   = default; // line 202
// line 203
    CUDA_BOTH T&               operator()(int l, int m, int n) { return m_pData[((n * M) + m) * L + l]; } // line 204
    static constexpr CUDA_BOTH size_t num_elem() { return L * M * N; } // line 205
// line 206
private: // line 207
    T* m_pData = nullptr; // line 208
}; // line 209
// line 210
//============================================================================= // line 211
// Type Conversion Templates // line 212
//============================================================================= // line 213
// line 214
// clang-format off // line 215
template <typename T> CUDA_BOTH_INLINE T         cuGet(int); // line 216
template<>            CUDA_BOTH_INLINE float     cuGet(int x) { return(float(x)); } // line 217
template<>            CUDA_BOTH_INLINE __half    cuGet(int x) { return(__half(x)); } // line 218
template<>            CUDA_BOTH_INLINE cuComplex cuGet(int x) { return(make_cuComplex(float(x), 0.0f)); } // line 219
template<>            CUDA_BOTH_INLINE __half2   cuGet(int x) { return(make_half2(__half(x), 0.0));} // line 220
// line 221
template <typename T> CUDA_BOTH_INLINE T         cuGet(float); // line 222
template<>            CUDA_BOTH_INLINE float     cuGet(float x) { return(float(x)); } // line 223
template<>            CUDA_BOTH_INLINE cuComplex cuGet(float x) { return(make_cuComplex(x, 0.0f)); } // line 224
template<>            CUDA_BOTH_INLINE __half2   cuGet(float x) { return(make_half2(x, 0.0f)); } // line 225
// line 226
template <typename T> CUDA_BOTH_INLINE T         cuGet(__half); // line 227
template<>            CUDA_BOTH_INLINE __half    cuGet(__half x) { return x; } // line 228
template<>            CUDA_BOTH_INLINE __half2   cuGet(__half x) { return(make_half2(x, 0.0f)); } // line 229
// line 230
template <typename T> CUDA_BOTH_INLINE T         cuAbs(T); // line 231
template<>            CUDA_BOTH_INLINE float     cuAbs(float x) { return(fabsf(x)); } // line 232
// line 233
//============================================================================= // line 234
// Complex Number Operations // line 235
//============================================================================= // line 236
// line 237
static CUDA_BOTH_INLINE float     cuReal(cuComplex x)                          { return cuCrealf(x); } // line 238
static CUDA_BOTH_INLINE float     cuImag(cuComplex x)                          { return cuCimagf(x); } // line 239
static CUDA_BOTH_INLINE cuComplex cuConj(cuComplex x)                          { return cuConjf(x); } // line 240
static CUDA_BOTH_INLINE cuComplex operator*(cuComplex x, float y)              { return make_cuComplex(cuCrealf(x) * y, cuCimagf(x) * y); } // line 241
static CUDA_BOTH_INLINE cuComplex operator+=(cuComplex &x, float y)            { x = make_cuComplex(cuCrealf(x) + y, cuCimagf(x)); return x; } // line 242
static CUDA_BOTH_INLINE cuComplex operator*=(cuComplex &x, float y)            { x = make_cuComplex(cuCrealf(x) * y, cuCimagf(x) * y); return x; } // line 243
static CUDA_BOTH_INLINE cuComplex cuCma(cuComplex x, cuComplex y, cuComplex a) { return cuCfmaf(x, y,a); } // a = (x*y) + a; // line 244
static CUDA_BOTH_INLINE cuComplex cuCmul(cuComplex x, cuComplex y)             { return cuCmulf(x, y); } // complex mul // line 245
static CUDA_BOTH_INLINE cuComplex operator+(cuComplex x, cuComplex y)          { return cuCaddf(x, y); } // line 246
static CUDA_BOTH_INLINE cuComplex operator-(cuComplex x, cuComplex y)          { return cuCsubf(x, y); } // line 247
static CUDA_BOTH_INLINE cuComplex operator+=(cuComplex &x, cuComplex y)        { x = cuCaddf(x, y); return x; }; // line 248
// line 249
// Arithmetic functions for half-precision complex // line 250
static CUDA_INLINE __half  cuReal(__half2 x)                        { return x.x; } // line 251
static CUDA_INLINE __half  cuImag(__half2 x)                        { return x.y; } // line 252
static CUDA_INLINE __half2 cuConj(__half2 x)                        { return conj_fast(x); } // line 253
static CUDA_INLINE __half2 operator*(__half2 x, __half y)           { return __hmul2(x, make_half2(y, y)); } // line 254
static CUDA_INLINE __half2 operator+=(__half2 &x, __half y)         { x = make_half2(cuReal(x) + y, cuImag(x)); return x; } // line 255
static CUDA_INLINE __half2 operator*=(__half2 &x, __half y)         { x = __hmul2(x, make_half2(y, y)); return x; } // line 256
static CUDA_INLINE __half2 cuCma(__half2 x, __half2 y, __half2 a)   { return __hcmadd(x,y,a); } // acc = (x*y) + a; // line 257
static CUDA_INLINE __half2 cuCmul(__half2 x, __half2 y)             { return __hcmadd(x,y, __float2half2_rn(0.f)); } // complex mul // line 258
// line 259
// clang-format on // line 260
// line 261
//============================================================================= // line 262
// QAM Tag Mapping Templates // line 263
//============================================================================= // line 264
// line 265
// Use tag dispatching to invoke different behaviours (different functions) for each QAM // line 266
template <QAM_t> // line 267
struct QAMEnumToTagMap; // line 268
// line 269
// Only even QAMs supported by 3GPP // line 270
template <> // line 271
struct QAMEnumToTagMap<QAM_t::QAM_4> // line 272
{ // line 273
    struct QAM4Tag {}; // line 274
}; // line 275
// line 276
template <> // line 277
struct QAMEnumToTagMap<QAM_t::QAM_16> // line 278
{ // line 279
    struct QAM16Tag {}; // line 280
}; // line 281
// line 282
template <> // line 283
struct QAMEnumToTagMap<QAM_t::QAM_64> // line 284
{ // line 285
    struct QAM64Tag {}; // line 286
}; // line 287
// line 288
template <> // line 289
struct QAMEnumToTagMap<QAM_t::QAM_256> // line 290
{ // line 291
    struct QAM256Tag {}; // line 292
}; // line 293
// line 294
} // namespace channel_eq // line 295
