#ifdef ZIMG_X86

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>
#include <immintrin.h>
#include "common/align.h"
#include "common/ccdep.h"
#include "common/x86/cpuinfo_x86.h"
#include "colorspace/gamma.h"
#include "colorspace/matrix3.h"
#include "colorspace/operation.h"
#include "colorspace/operation_impl.h"
#include "operation_impl_x86.h"

#include "common/x86/avx2_util.h"

namespace zimg::colorspace {

namespace {

constexpr unsigned LUT_DEPTH = 16;


inline FORCE_INLINE void copylut_i32_ps(float *dst, const float *lut, __m128i idx)
{
#if SIZE_MAX >= UINT64_MAX
	uint64_t tmp0 = _mm_cvtsi128_si64(idx);
	uint64_t tmp1 = _mm_extract_epi64(idx, 1);

	dst[0] = lut[tmp0 & 0xFFFFFFFFU];
	dst[1] = lut[tmp0 >> 32];
	dst[2] = lut[tmp1 & 0xFFFFFFFFU];
	dst[3] = lut[tmp1 >> 32];
#else
	dst[0] = lut[_mm_cvtsi128_si32(idx)];
	dst[1] = lut[_mm_extract_epi32(idx, 1)];
	dst[2] = lut[_mm_extract_epi32(idx, 2)];
	dst[3] = lut[_mm_extract_epi32(idx, 3)];
#endif
}


inline FORCE_INLINE void matrix_filter_line_avx2_xiter(unsigned j, const float *src0, const float *src1, const float *src2,
                                                       const __m256 &c00, const __m256 &c01, const __m256 &c02,
                                                       const __m256 &c10, const __m256 &c11, const __m256 &c12,
                                                       const __m256 &c20, const __m256 &c21, const __m256 &c22,
                                                       __m256 &out0, __m256 &out1, __m256 &out2)
{
	__m256 a = _mm256_load_ps(src0 + j);
	__m256 b = _mm256_load_ps(src1 + j);
	__m256 c = _mm256_load_ps(src2 + j);
	__m256 x, y, z;

	x = _mm256_mul_ps(c00, a);
	x = _mm256_fmadd_ps(c01, b, x);
	x = _mm256_fmadd_ps(c02, c, x);
	out0 = x;

	y = _mm256_mul_ps(c10, a);
	y = _mm256_fmadd_ps(c11, b, y);
	y = _mm256_fmadd_ps(c12, c, y);
	out1 = y;

	z = _mm256_mul_ps(c20, a);
	z = _mm256_fmadd_ps(c21, b, z);
	z = _mm256_fmadd_ps(c22, c, z);
	out2 = z;
}

void matrix_filter_line_avx2(const float *matrix, const float * const * RESTRICT src, float * const * RESTRICT dst, unsigned left, unsigned right)
{
	const float *src0 = src[0];
	const float *src1 = src[1];
	const float *src2 = src[2];
	float *dst0 = dst[0];
	float *dst1 = dst[1];
	float *dst2 = dst[2];

	const __m256 c00 = _mm256_broadcast_ss(matrix + 0);
	const __m256 c01 = _mm256_broadcast_ss(matrix + 1);
	const __m256 c02 = _mm256_broadcast_ss(matrix + 2);
	const __m256 c10 = _mm256_broadcast_ss(matrix + 3);
	const __m256 c11 = _mm256_broadcast_ss(matrix + 4);
	const __m256 c12 = _mm256_broadcast_ss(matrix + 5);
	const __m256 c20 = _mm256_broadcast_ss(matrix + 6);
	const __m256 c21 = _mm256_broadcast_ss(matrix + 7);
	const __m256 c22 = _mm256_broadcast_ss(matrix + 8);
	__m256 out0, out1, out2;

	unsigned vec_left = ceil_n(left, 8);
	unsigned vec_right = floor_n(right, 8);

#define XITER matrix_filter_line_avx2_xiter
#define XARGS src0, src1, src2, c00, c01, c02, c10, c11, c12, c20, c21, c22, out0, out1, out2
	if (left != vec_left) {
		XITER(vec_left - 8, XARGS);

		mm256_store_idxhi_ps(dst0 + vec_left - 8, out0, left % 8);
		mm256_store_idxhi_ps(dst1 + vec_left - 8, out1, left % 8);
		mm256_store_idxhi_ps(dst2 + vec_left - 8, out2, left % 8);
	}

	for (unsigned j = vec_left; j < vec_right; j += 8) {
		XITER(j, XARGS);

		_mm256_store_ps(dst0 + j, out0);
		_mm256_store_ps(dst1 + j, out1);
		_mm256_store_ps(dst2 + j, out2);
	}

	if (right != vec_right) {
		XITER(vec_right, XARGS);

		mm256_store_idxlo_ps(dst0 + vec_right, out0, right % 8);
		mm256_store_idxlo_ps(dst1 + vec_right, out1, right % 8);
		mm256_store_idxlo_ps(dst2 + vec_right, out2, right % 8);
	}
#undef XITER
#undef XARGS
}

void to_linear_lut_filter_line_gather(const float *RESTRICT lut, unsigned lut_depth, const float *src, float *dst, unsigned left, unsigned right)
{
	unsigned vec_left = ceil_n(left, 8);
	unsigned vec_right = floor_n(right, 8);

	const int32_t lut_limit = static_cast<int32_t>(1) << lut_depth;

	const __m256 scale = _mm256_set1_ps(0.5f * lut_limit);
	const __m256 offset = _mm256_set1_ps(0.25f * lut_limit);
	const __m256i zero = _mm256_setzero_si256();
	const __m256i limit = _mm256_set1_epi32(lut_limit);

	for (unsigned j = left; j < vec_left; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_cvt_ss2si(_mm_fmadd_ss(x, _mm256_castps256_ps128(scale), _mm256_castps256_ps128(offset)));
		dst[j] = lut[std::clamp(idx, 0, lut_limit)];
	}
	for (unsigned j = vec_left; j < vec_right; j += 8) {
		__m256 x;
		__m256i xi;

		x = _mm256_load_ps(src + j);
		x = _mm256_fmadd_ps(x, scale, offset);
		xi = _mm256_cvtps_epi32(x);
		xi = _mm256_max_epi32(xi, zero);
		xi = _mm256_min_epi32(xi, limit);
		x = _mm256_i32gather_ps(lut, xi, sizeof(float));
		_mm256_store_ps(dst + j, x);
	}
	for (unsigned j = vec_right; j < right; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_cvt_ss2si(_mm_fmadd_ss(x, _mm256_castps256_ps128(scale), _mm256_castps256_ps128(offset)));
		dst[j] = lut[std::clamp(idx, 0, lut_limit)];
	}
}

void to_linear_lut_filter_line_nogather(const float *RESTRICT lut, unsigned lut_depth, const float *src, float *dst, unsigned left, unsigned right)
{
	unsigned vec_left = ceil_n(left, 4);
	unsigned vec_right = floor_n(right, 4);

	const int32_t lut_limit = static_cast<int32_t>(1) << lut_depth;

	const __m128 scale = _mm_set_ps1(0.5f * lut_limit);
	const __m128 offset = _mm_set_ps1(0.25f * lut_limit);
	const __m128i zero = _mm_setzero_si128();
	const __m128i limit = _mm_set1_epi32(lut_limit);

	for (unsigned j = left; j < vec_left; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_cvt_ss2si(_mm_fmadd_ss(x, scale, offset));
		dst[j] = lut[std::clamp(idx, 0, lut_limit)];
	}
	for (unsigned j = vec_left; j < vec_right; j += 4) {
		__m128 x;
		__m128i xi;

		x = _mm_load_ps(src + j);
		x = _mm_fmadd_ps(x, scale, offset);
		xi = _mm_cvtps_epi32(x);
		xi = _mm_max_epi32(xi, zero);
		xi = _mm_min_epi32(xi, limit);

		copylut_i32_ps(dst + j, lut, xi);
	}
	for (unsigned j = vec_right; j < right; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_cvt_ss2si(_mm_fmadd_ss(x, scale, offset));
		dst[j] = lut[std::clamp(idx, 0, lut_limit)];
	}
}

void to_gamma_lut_filter_line_gather(const float *RESTRICT lut, const float *src, float *dst, unsigned left, unsigned right)
{
	unsigned vec_left = ceil_n(left, 8);
	unsigned vec_right = floor_n(right, 8);

	for (unsigned j = left; j < vec_left; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_extract_epi16(_mm_cvtps_ph(x, 0), 0);
		dst[j] = lut[idx];
	}
	for (unsigned j = vec_left; j < vec_right; j += 8) {
		__m256 x;
		__m256i xi;

		x = _mm256_load_ps(src + j);
		xi = _mm256_cvtepu16_epi32(_mm256_cvtps_ph(x, 0));
		x = _mm256_i32gather_ps(lut, xi, sizeof(float));
		_mm256_store_ps(dst + j, x);
	}
	for (unsigned j = vec_right; j < right; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_extract_epi16(_mm_cvtps_ph(x, 0), 0);
		dst[j] = lut[idx];
	}
}

void to_gamma_lut_filter_line_nogather(const float *RESTRICT lut, const float *src, float *dst, unsigned left, unsigned right)
{
	unsigned vec_left = ceil_n(left, 4);
	unsigned vec_right = floor_n(right, 4);

	for (unsigned j = left; j < vec_left; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_extract_epi16(_mm_cvtps_ph(x, 0), 0);
		dst[j] = lut[idx];
	}
	for (unsigned j = vec_left; j < vec_right; j += 4) {
		__m128 x;
		__m128i xi;

		x = _mm_load_ps(src + j);
		xi = _mm_cvtepu16_epi32(_mm_cvtps_ph(x, 0));
		copylut_i32_ps(dst + j, lut, xi);
	}
	for (unsigned j = vec_right; j < right; ++j) {
		__m128 x = _mm_load_ss(src + j);
		int idx = _mm_extract_epi16(_mm_cvtps_ph(x, 0), 0);
		dst[j] = lut[idx];
	}
}


class MatrixOperationAVX2 final : public MatrixOperationImpl {
public:
	explicit MatrixOperationAVX2(const Matrix3x3 &m) : MatrixOperationImpl(m) {}

	unsigned alignment_mask() const noexcept override { return 0x7; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		matrix_filter_line_avx2(static_cast<const float *>(&m_matrix[0][0]), src, dst, left, right);
	}
};

class ToLinearLutOperationAVX2 : public Operation {
public:
	std::vector<float> m_lut;
	unsigned m_lut_depth;

	ToLinearLutOperationAVX2(gamma_func func, unsigned lut_depth, float postscale) :
		m_lut((1UL << lut_depth) + 1),
		m_lut_depth{ lut_depth }
	{
		EnsureSinglePrecision x87;

		// Allocate an extra LUT entry so that indexing can be done by multipying by a power of 2.
		for (size_t i = 0; i < m_lut.size(); ++i) {
			float x = static_cast<float>(i) / (1 << lut_depth) * 2.0f - 0.5f;
			m_lut[i] = func(x) * postscale;
		}
	}
};

class ToLinearLutOperationAVX2Gather final : public ToLinearLutOperationAVX2 {
public:
	using ToLinearLutOperationAVX2::ToLinearLutOperationAVX2;

	unsigned alignment_mask() const noexcept override { return 0x7; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		to_linear_lut_filter_line_gather(m_lut.data(), m_lut_depth, src[0], dst[0], left, right);
		to_linear_lut_filter_line_gather(m_lut.data(), m_lut_depth, src[1], dst[1], left, right);
		to_linear_lut_filter_line_gather(m_lut.data(), m_lut_depth, src[2], dst[2], left, right);
	}
};

class ToLinearLutOperationAVX2NoGather final : public ToLinearLutOperationAVX2 {
public:
	using ToLinearLutOperationAVX2::ToLinearLutOperationAVX2;

	unsigned alignment_mask() const noexcept override { return 0x3; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		to_linear_lut_filter_line_nogather(m_lut.data(), m_lut_depth, src[0], dst[0], left, right);
		to_linear_lut_filter_line_nogather(m_lut.data(), m_lut_depth, src[1], dst[1], left, right);
		to_linear_lut_filter_line_nogather(m_lut.data(), m_lut_depth, src[2], dst[2], left, right);
	}
};

class ToGammaLutOperationAVX2 : public Operation {
public:
	std::vector<float> m_lut;

	ToGammaLutOperationAVX2(gamma_func func, float prescale) :
		m_lut(static_cast<uint32_t>(UINT16_MAX) + 1)
	{
		EnsureSinglePrecision x87;

		for (size_t i = 0; i <= UINT16_MAX; ++i) {
			uint16_t half = static_cast<uint16_t>(i);
			float x = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(half)));
			m_lut[i] = func(x * prescale);
		}
	}
};

class ToGammaLutOperationAVX2Gather final : public ToGammaLutOperationAVX2 {
public:
	using ToGammaLutOperationAVX2::ToGammaLutOperationAVX2;

	unsigned alignment_mask() const noexcept override { return 0x7; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		to_gamma_lut_filter_line_gather(m_lut.data(), src[0], dst[0], left, right);
		to_gamma_lut_filter_line_gather(m_lut.data(), src[1], dst[1], left, right);
		to_gamma_lut_filter_line_gather(m_lut.data(), src[2], dst[2], left, right);
	}
};

class ToGammaLutOperationAVX2NoGather final : public ToGammaLutOperationAVX2 {
public:
	using ToGammaLutOperationAVX2::ToGammaLutOperationAVX2;

	unsigned alignment_mask() const noexcept override { return 0x3; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		to_gamma_lut_filter_line_nogather(m_lut.data(), src[0], dst[0], left, right);
		to_gamma_lut_filter_line_nogather(m_lut.data(), src[1], dst[1], left, right);
		to_gamma_lut_filter_line_nogather(m_lut.data(), src[2], dst[2], left, right);
	}
};


// Polynomial coefficients generated by Chebyshev interpolation in float64
// and rounded to nearest float32:
// - ln(1 + r) = r + r^2 * P_7(r) on [sqrt(0.5) - 1, sqrt(2) - 1], max err 2.2e-8 (<= 1 ULP over [FLT_MIN, FLT_MAX])
// - 2^f = 1 + f * Q_5(f) on [-0.5, 0.5], max err 7.3e-9
inline FORCE_INLINE __m256 arib_ln_mant_ps(__m256 m)
{
	__m256 r = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
	__m256 p = _mm256_set1_ps(0.0900420249f);
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(-0.142577946f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.148064598f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(-0.165750474f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.199731052f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(-0.250016093f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.333336592f));
	p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(-0.49999994f));
	__m256 r2 = _mm256_mul_ps(r, r);
	return _mm256_fmadd_ps(r2, p, r);
}

inline FORCE_INLINE __m256 arib_exp2_poly_ps(__m256 f)
{
	__m256 p = _mm256_set1_ps(0.000154614463f);
	p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.00133908668f));
	p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.00961805694f));
	p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0555035695f));
	p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.240226507f));
	p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.693147182f));
	return _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0f));
}

inline FORCE_INLINE __m256 arib_pow2i_ps(__m256i q)
{
	__m256i biased = _mm256_add_epi32(q, _mm256_set1_epi32(127));
	return _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
}

inline FORCE_INLINE __m256 arib_fast_ln_ps(__m256 x)
{
	// Match std::max(x, FLT_MIN) NaN semantics (FLT_MIN first keeps NaN in x).
	__m256 xc = _mm256_max_ps(_mm256_set1_ps(FLT_MIN), x);
	__m256i u = _mm256_castps_si256(xc);
	__m256i ua = _mm256_sub_epi32(u, _mm256_set1_epi32(0x3f3504f3));
	__m256 eu = _mm256_cvtepi32_ps(_mm256_srai_epi32(ua, 23));
	__m256 m = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(ua, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f3504f3)));
	__m256 ln_m = arib_ln_mant_ps(m);
	__m256 res = _mm256_fmadd_ps(eu, _mm256_set1_ps(0.693147182f), ln_m);
	// Preserve +INFINITY and NaN (xc > FLT_MAX or unordered).
	return _mm256_blendv_ps(res, xc, _mm256_cmp_ps(xc, _mm256_set1_ps(FLT_MAX), _CMP_NLE_UQ));
}

inline FORCE_INLINE __m256 arib_fast_exp2_ps(__m256 x)
{
	const __m256 lo = _mm256_set1_ps(-126.0f);
	const __m256 hi = _mm256_set1_ps(127.0f);
	const __m256 magic = _mm256_set1_ps(12582912.0f); // 1.5 * 2^23
	const __m256i magic_i = _mm256_set1_epi32(0x4b400000);

	__m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
	__m256 qm = _mm256_add_ps(xc, magic);
	__m256 k = _mm256_sub_ps(qm, magic);
	__m256i ki = _mm256_sub_epi32(_mm256_castps_si256(qm), magic_i);
	__m256 f = _mm256_sub_ps(xc, k);
	__m256 z = _mm256_mul_ps(arib_exp2_poly_ps(f), arib_pow2i_ps(ki));

	z = _mm256_blendv_ps(z, _mm256_setzero_ps(), _mm256_cmp_ps(x, lo, _CMP_LT_OQ));
	z = _mm256_blendv_ps(z, _mm256_set1_ps(INFINITY), _mm256_cmp_ps(x, hi, _CMP_GT_OQ));
	return _mm256_blendv_ps(z, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

// Split-exponent pow(x, p) for positive normal x >= FLT_MIN (<= 1 ULP across [FLT_MIN, FLT_MAX]).
// Splits eu * p via hi + lo so the exponent error does not amplify by |log2(x)|.
inline FORCE_INLINE __m256 arib_fast_pow_const_ps(__m256 x, __m256 p_hi, __m256 p_lo, __m256 p_over_ln2, __m256 inf_val)
{
	const __m256 magic = _mm256_set1_ps(12582912.0f);
	const __m256i magic_i = _mm256_set1_epi32(0x4b400000);

	__m256 xc = _mm256_max_ps(_mm256_set1_ps(FLT_MIN), x);
	__m256i u = _mm256_castps_si256(xc);
	__m256i ua = _mm256_sub_epi32(u, _mm256_set1_epi32(0x3f3504f3));
	__m256 eu = _mm256_cvtepi32_ps(_mm256_srai_epi32(ua, 23));
	__m256 m = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(ua, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f3504f3)));
	__m256 ln_m = arib_ln_mant_ps(m);

	__m256 eh = _mm256_mul_ps(eu, p_hi);
	__m256 neg_eh = _mm256_sub_ps(_mm256_setzero_ps(), eh);
	__m256 el = _mm256_fmadd_ps(eu, p_lo, _mm256_fmadd_ps(eu, p_hi, neg_eh));

	__m256 km = _mm256_add_ps(eh, magic);
	__m256 k = _mm256_sub_ps(km, magic);
	__m256i ki = _mm256_sub_epi32(_mm256_castps_si256(km), magic_i);
	__m256 eh_rem = _mm256_sub_ps(eh, k);

	__m256 f0 = _mm256_add_ps(eh_rem, _mm256_fmadd_ps(ln_m, p_over_ln2, el));
	__m256 dkm = _mm256_add_ps(f0, magic);
	__m256 dk = _mm256_sub_ps(dkm, magic);
	__m256i dki = _mm256_sub_epi32(_mm256_castps_si256(dkm), magic_i);
	__m256 f = _mm256_sub_ps(f0, dk);
	__m256i k_tot = _mm256_add_epi32(ki, dki);

	__m256 res = _mm256_mul_ps(arib_exp2_poly_ps(f), arib_pow2i_ps(k_tot));
	res = _mm256_blendv_ps(res, inf_val, _mm256_cmp_ps(xc, _mm256_set1_ps(INFINITY), _CMP_EQ_OQ));
	return _mm256_blendv_ps(res, xc, _mm256_cmp_ps(xc, xc, _CMP_UNORD_Q));
}

inline FORCE_INLINE __m256 arib_b67_oetf_ps(__m256 x)
{
	constexpr float ARIB_B67_A = 0.17883277f;
	constexpr float ARIB_B67_B = 0.28466892f;
	constexpr float ARIB_B67_C = 0.55991073f;

	__m256 xc = _mm256_max_ps(_mm256_setzero_ps(), x);
	__m256 lo = _mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(3.0f), xc));
	__m256 arg = _mm256_fmadd_ps(_mm256_set1_ps(12.0f), xc, _mm256_set1_ps(-ARIB_B67_B));
	__m256 hi = _mm256_fmadd_ps(_mm256_set1_ps(ARIB_B67_A), arib_fast_ln_ps(arg), _mm256_set1_ps(ARIB_B67_C));
	__m256 mask = _mm256_cmp_ps(xc, _mm256_set1_ps(1.0f / 12.0f), _CMP_LE_OQ);
	return _mm256_blendv_ps(hi, lo, mask);
}

inline FORCE_INLINE __m256 arib_b67_inverse_oetf_ps(__m256 x)
{
	constexpr float ARIB_B67_B = 0.28466892f;
	constexpr float INV_A_LN2 = 8.06728554f;      // 1 / (ARIB_B67_A * ln 2)
	constexpr float NEG_C_A_LN2 = -4.51695967f;   // -ARIB_B67_C / (ARIB_B67_A * ln 2)

	__m256 xc = _mm256_max_ps(_mm256_setzero_ps(), x);
	__m256 lo = _mm256_mul_ps(_mm256_mul_ps(xc, xc), _mm256_set1_ps(1.0f / 3.0f));
	__m256 arg = _mm256_fmadd_ps(xc, _mm256_set1_ps(INV_A_LN2), _mm256_set1_ps(NEG_C_A_LN2));
	__m256 hi = _mm256_mul_ps(_mm256_add_ps(arib_fast_exp2_ps(arg), _mm256_set1_ps(ARIB_B67_B)), _mm256_set1_ps(1.0f / 12.0f));
	__m256 mask = _mm256_cmp_ps(xc, _mm256_set1_ps(0.5f), _CMP_LE_OQ);
	return _mm256_blendv_ps(hi, lo, mask);
}

static void arib_b67_filter_line_avx2_xiter(unsigned j, const float *src0, const float *src1, const float *src2,
                                            const __m256 &kr, const __m256 &kg, const __m256 &kb, const __m256 &scale,
                                            __m256 &out0, __m256 &out1, __m256 &out2)
{
	// (1.0 - 1.2) / 1.2 = -1/6 split into hi + lo float32 parts.
	const __m256 p_hi = _mm256_set1_ps(-0.166666672f);
	const __m256 p_lo = _mm256_set1_ps(4.96705388e-09f);
	const __m256 p_ln2 = _mm256_set1_ps(-0.240449175f); // -1 / (6 * ln 2)

	__m256 r = _mm256_mul_ps(_mm256_load_ps(src0 + j), scale);
	__m256 g = _mm256_mul_ps(_mm256_load_ps(src1 + j), scale);
	__m256 b = _mm256_mul_ps(_mm256_load_ps(src2 + j), scale);

	__m256 yd = _mm256_mul_ps(kr, r);
	yd = _mm256_fmadd_ps(kg, g, yd);
	yd = _mm256_fmadd_ps(kb, b, yd);
	yd = _mm256_max_ps(_mm256_set1_ps(FLT_MIN), yd);

	__m256 ys_inv = arib_fast_pow_const_ps(yd, p_hi, p_lo, p_ln2, _mm256_setzero_ps());
	out0 = arib_b67_oetf_ps(_mm256_mul_ps(r, ys_inv));
	out1 = arib_b67_oetf_ps(_mm256_mul_ps(g, ys_inv));
	out2 = arib_b67_oetf_ps(_mm256_mul_ps(b, ys_inv));
}

void arib_b67_filter_line_avx2(float m_kr, float m_kg, float m_kb, float m_scale,
                               const float * const * RESTRICT src, float * const * RESTRICT dst, unsigned left, unsigned right)
{
	const float *src0 = src[0];
	const float *src1 = src[1];
	const float *src2 = src[2];
	float *dst0 = dst[0];
	float *dst1 = dst[1];
	float *dst2 = dst[2];

	const __m256 kr = _mm256_set1_ps(m_kr);
	const __m256 kg = _mm256_set1_ps(m_kg);
	const __m256 kb = _mm256_set1_ps(m_kb);
	const __m256 scale = _mm256_set1_ps(m_scale);
	__m256 out0, out1, out2;

	unsigned vec_left = ceil_n(left, 8);
	unsigned vec_right = floor_n(right, 8);

	if (left != vec_left) {
		arib_b67_filter_line_avx2_xiter(vec_left - 8, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		mm256_store_idxhi_ps(dst0 + vec_left - 8, out0, left % 8);
		mm256_store_idxhi_ps(dst1 + vec_left - 8, out1, left % 8);
		mm256_store_idxhi_ps(dst2 + vec_left - 8, out2, left % 8);
	}

	for (unsigned j = vec_left; j < vec_right; j += 8) {
		arib_b67_filter_line_avx2_xiter(j, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		_mm256_store_ps(dst0 + j, out0);
		_mm256_store_ps(dst1 + j, out1);
		_mm256_store_ps(dst2 + j, out2);
	}

	if (right != vec_right) {
		arib_b67_filter_line_avx2_xiter(vec_right, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		mm256_store_idxlo_ps(dst0 + vec_right, out0, right % 8);
		mm256_store_idxlo_ps(dst1 + vec_right, out1, right % 8);
		mm256_store_idxlo_ps(dst2 + vec_right, out2, right % 8);
	}
}

static void arib_b67_inverse_filter_line_avx2_xiter(unsigned j, const float *src0, const float *src1, const float *src2,
                                                    const __m256 &kr, const __m256 &kg, const __m256 &kb, const __m256 &scale,
                                                    __m256 &out0, __m256 &out1, __m256 &out2)
{
	// 1.2 - 1.0 = 0.2 split into hi + lo float32 parts.
	const __m256 p_hi = _mm256_set1_ps(0.200000003f);
	const __m256 p_lo = _mm256_set1_ps(-2.98023228e-09f);
	const __m256 p_ln2 = _mm256_set1_ps(0.288539022f); // 1 / (5 * ln 2)

	__m256 r = arib_b67_inverse_oetf_ps(_mm256_load_ps(src0 + j));
	__m256 g = arib_b67_inverse_oetf_ps(_mm256_load_ps(src1 + j));
	__m256 b = arib_b67_inverse_oetf_ps(_mm256_load_ps(src2 + j));

	__m256 ys = _mm256_mul_ps(kr, r);
	ys = _mm256_fmadd_ps(kg, g, ys);
	ys = _mm256_fmadd_ps(kb, b, ys);
	ys = _mm256_max_ps(_mm256_set1_ps(FLT_MIN), ys);
	ys = arib_fast_pow_const_ps(ys, p_hi, p_lo, p_ln2, _mm256_set1_ps(INFINITY));

	out0 = _mm256_mul_ps(_mm256_mul_ps(r, ys), scale);
	out1 = _mm256_mul_ps(_mm256_mul_ps(g, ys), scale);
	out2 = _mm256_mul_ps(_mm256_mul_ps(b, ys), scale);
}

void arib_b67_inverse_filter_line_avx2(float m_kr, float m_kg, float m_kb, float m_scale,
                                       const float * const * RESTRICT src, float * const * RESTRICT dst, unsigned left, unsigned right)
{
	const float *src0 = src[0];
	const float *src1 = src[1];
	const float *src2 = src[2];
	float *dst0 = dst[0];
	float *dst1 = dst[1];
	float *dst2 = dst[2];

	const __m256 kr = _mm256_set1_ps(m_kr);
	const __m256 kg = _mm256_set1_ps(m_kg);
	const __m256 kb = _mm256_set1_ps(m_kb);
	const __m256 scale = _mm256_set1_ps(m_scale);
	__m256 out0, out1, out2;

	unsigned vec_left = ceil_n(left, 8);
	unsigned vec_right = floor_n(right, 8);

	if (left != vec_left) {
		arib_b67_inverse_filter_line_avx2_xiter(vec_left - 8, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		mm256_store_idxhi_ps(dst0 + vec_left - 8, out0, left % 8);
		mm256_store_idxhi_ps(dst1 + vec_left - 8, out1, left % 8);
		mm256_store_idxhi_ps(dst2 + vec_left - 8, out2, left % 8);
	}

	for (unsigned j = vec_left; j < vec_right; j += 8) {
		arib_b67_inverse_filter_line_avx2_xiter(j, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		_mm256_store_ps(dst0 + j, out0);
		_mm256_store_ps(dst1 + j, out1);
		_mm256_store_ps(dst2 + j, out2);
	}

	if (right != vec_right) {
		arib_b67_inverse_filter_line_avx2_xiter(vec_right, src0, src1, src2, kr, kg, kb, scale, out0, out1, out2);
		mm256_store_idxlo_ps(dst0 + vec_right, out0, right % 8);
		mm256_store_idxlo_ps(dst1 + vec_right, out1, right % 8);
		mm256_store_idxlo_ps(dst2 + vec_right, out2, right % 8);
	}
}

class AribB67OperationAVX2 final : public Operation {
	float m_kr;
	float m_kg;
	float m_kb;
	float m_scale;
public:
	AribB67OperationAVX2(double kr, double kg, double kb, float scale) :
		m_kr{ static_cast<float>(kr) },
		m_kg{ static_cast<float>(kg) },
		m_kb{ static_cast<float>(kb) },
		m_scale{ scale }
	{}

	unsigned alignment_mask() const noexcept override { return 0x7; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		arib_b67_filter_line_avx2(m_kr, m_kg, m_kb, m_scale, src, dst, left, right);
	}
};

class AribB67InverseOperationAVX2 final : public Operation {
	float m_kr;
	float m_kg;
	float m_kb;
	float m_scale;
public:
	AribB67InverseOperationAVX2(double kr, double kg, double kb, float scale) :
		m_kr{ static_cast<float>(kr) },
		m_kg{ static_cast<float>(kg) },
		m_kb{ static_cast<float>(kb) },
		m_scale{ scale }
	{}

	unsigned alignment_mask() const noexcept override { return 0x7; }

	void process(const float * const *src, float * const *dst, unsigned left, unsigned right) const noexcept override
	{
		arib_b67_inverse_filter_line_avx2(m_kr, m_kg, m_kb, m_scale, src, dst, left, right);
	}
};

} // namespace


std::unique_ptr<Operation> create_matrix_operation_avx2(const Matrix3x3 &m)
{
	return std::make_unique<MatrixOperationAVX2>(m);
}

std::unique_ptr<Operation> create_gamma_operation_avx2(const TransferFunction &transfer, const OperationParams &params)
{
	if (!params.approximate_gamma)
		return nullptr;

	X86Capabilities caps = query_x86_capabilities();

	if (cpu_has_slow_gather(caps))
		return std::make_unique<ToGammaLutOperationAVX2NoGather>(transfer.to_gamma, transfer.to_gamma_scale);
	else
		return std::make_unique<ToGammaLutOperationAVX2Gather>(transfer.to_gamma, transfer.to_gamma_scale);
}

std::unique_ptr<Operation> create_inverse_gamma_operation_avx2(const TransferFunction &transfer, const OperationParams &params)
{
	if (!params.approximate_gamma)
		return nullptr;

	X86Capabilities caps = query_x86_capabilities();

	if (cpu_has_slow_gather(caps))
		return std::make_unique<ToLinearLutOperationAVX2NoGather>(transfer.to_linear, LUT_DEPTH, transfer.to_linear_scale);
	else
		return std::make_unique<ToLinearLutOperationAVX2Gather>(transfer.to_linear, LUT_DEPTH, transfer.to_linear_scale);
}

std::unique_ptr<Operation> create_arib_b67_operation_avx2(const Matrix3x3 &m, float scale)
{
	return std::make_unique<AribB67OperationAVX2>(m[0][0], m[0][1], m[0][2], scale);
}

std::unique_ptr<Operation> create_inverse_arib_b67_operation_avx2(const Matrix3x3 &m, float scale)
{
	return std::make_unique<AribB67InverseOperationAVX2>(m[0][0], m[0][1], m[0][2], scale);
}

} // namespace zimg::colorspace

#endif // ZIMG_X86
