//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/common/bitpacking.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/assert.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/helper.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/numeric_utils.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

// MSVC does not support restrict on pointers to dependent types.
#if defined(_MSC_VER) && !defined(__clang__)
#define DUCKDB_BITPACKING_RESTRICT
#else
#define DUCKDB_BITPACKING_RESTRICT __restrict
#endif

namespace duckdb_bitpacking {
namespace internal {
static constexpr uint32_t BITPACKING_GROUP_SIZE = 32;

//! The storage format uses native 8/16-bit words for narrow integers and native 32-bit words otherwise.
template <class T>
using PackedWord = std::conditional_t<(sizeof(T) < sizeof(uint32_t)), T, uint32_t>;

template <uint32_t WIDTH>
static constexpr uint64_t Mask() {
	if constexpr (WIDTH == 64) {
		return ~uint64_t(0);
	} else {
		return (uint64_t(1) << WIDTH) - 1;
	}
}

template <uint32_t WIDTH, class T, std::size_t INDEX>
static inline void UnpackValue(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                               T frame) {
	using Word = PackedWord<T>;
	constexpr uint32_t WORD_BITS = sizeof(Word) * 8;
	constexpr auto SHIFT = (INDEX * WIDTH) % WORD_BITS;
	auto word = in + (INDEX * WIDTH / WORD_BITS) * sizeof(Word);
	T value = duckdb::Load<Word>(word) >> SHIFT;
	if constexpr (SHIFT + WIDTH > WORD_BITS) {
		value |= T(duckdb::Load<Word>(word + sizeof(Word))) << (WORD_BITS - SHIFT);
	}
	if constexpr (SHIFT + WIDTH > 2 * WORD_BITS) {
		value |= T(duckdb::Load<Word>(word + 2 * sizeof(Word))) << (2 * WORD_BITS - SHIFT);
	}
	out[INDEX] = T((value & T(Mask<WIDTH>())) + frame);
}

template <uint32_t WIDTH, class T, std::size_t... I>
static inline void UnpackBlock(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out, T frame,
                               std::index_sequence<I...>) {
	(UnpackValue<WIDTH, T, I>(in, out, frame), ...);
}

template <uint32_t WIDTH, uint32_t VALUES>
using ByteTableWord = std::conditional_t<VALUES == 8, uint64_t, uint32_t>;

template <uint32_t WIDTH, uint32_t VALUES>
alignas(ByteTableWord<WIDTH, VALUES>) inline constexpr auto BYTE_EXPANSION_TABLE = []() {
	std::array<uint8_t[VALUES], 1u << (WIDTH * VALUES)> result {};
	auto entries = result.data();
	for (unsigned key = 0; key < result.size(); key++) {
		for (unsigned j = 0; j < VALUES; j++) {
			entries[key][j] = (key >> (j * WIDTH)) & ((1u << WIDTH) - 1);
		}
	}
	return result;
}();

template <uint32_t WIDTH, uint32_t VALUES, class T>
static inline void UnpackByteTable(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                                   std::size_t groups, T frame) {
	using Word = ByteTableWord<WIDTH, VALUES>;
	constexpr unsigned key_bits = VALUES * WIDTH;
	constexpr unsigned key_mask = (1u << key_bits) - 1;
	const auto &table = BYTE_EXPANSION_TABLE<WIDTH, VALUES>;
	// Residuals leave the top bit clear. Adding the low seven frame bits cannot carry into the next byte.
	constexpr Word byte_ones = Word(~Word(0)) / 255;
	const Word add = Word(frame & 127) * byte_ones;
	const Word sign = Word(frame & 128) * byte_ones;
	for (std::size_t g = 0; g < groups; g++) {
		for (unsigned i = 0; i < BITPACKING_GROUP_SIZE; i += VALUES) {
			const auto bit = i * WIDTH;
			const auto ptr = in + g * WIDTH * 4 + bit / 8;
			const auto key = key_bits == 8 ? *ptr : (duckdb::Load<uint16_t>(ptr) >> (bit % 8)) & key_mask;
			auto dst = out + g * BITPACKING_GROUP_SIZE + i;
			if constexpr (sizeof(T) == 1) {
				duckdb::Store<Word>((duckdb::Load<Word>(table[key]) + add) ^ sign, dst);
			} else {
				for (unsigned j = 0; j < VALUES; j++) {
					dst[j] = T(frame + table[key][j]);
				}
			}
		}
	}
}

template <uint32_t WIDTH, uint32_t LANE_BITS, uint32_t HALF>
static inline uint64_t ExpandWord(uint64_t value) {
	if constexpr (HALF == 0) {
		return value;
	} else {
		// Open a gap between the halves of each block, then expand each half in place.
		constexpr uint64_t upper_half = []() {
			uint64_t mask = 0;
			constexpr unsigned packed_half = HALF * WIDTH;
			for (unsigned pos = packed_half; pos < 64; pos += 2 * HALF * LANE_BITS) {
				mask |= ((UINT64_C(1) << packed_half) - 1) << pos;
			}
			return mask;
		}();
		auto expanded = (value & ~upper_half) | ((value & upper_half) << (HALF * (LANE_BITS - WIDTH)));
		return ExpandWord<WIDTH, LANE_BITS, HALF / 2>(expanded);
	}
}

template <uint32_t WIDTH, class T>
static inline void UnpackIntegerWords(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                                      std::size_t groups, T frame) {
	using Lane = std::conditional_t<(WIDTH < 8), uint8_t, std::conditional_t<(WIDTH < 16), uint16_t, uint32_t>>;
	constexpr unsigned lane_bits = sizeof(Lane) * 8;
	constexpr bool ADD_PACKED_FRAME = sizeof(T) == 1 || (sizeof(T) == 4 && WIDTH == 21);
	constexpr unsigned fields = sizeof(uint64_t) / sizeof(Lane);
	constexpr unsigned rows = sizeof(T) == 1 ? 8 : 2 * BITPACKING_GROUP_SIZE;
	constexpr unsigned stride = rows * WIDTH / 8;
	static_assert(stride >= sizeof(uint64_t) - fields * WIDTH / 8, "the next packet must cover the last word load");
	// Each field group starts at a multiple of 'fields' bits within the byte.
	static_assert(fields * WIDTH + (8 - fields) <= 64, "packed fields must fit in an unaligned word");
	constexpr auto packed_mask = (UINT64_C(1) << (fields * WIDTH)) - 1;
	auto unpack = [&](const uint8_t *src, T *dst) {
		uint64_t words[rows / fields];
		for (unsigned n = 0; n < rows / fields; n++) {
			const auto bit = n * fields * WIDTH;
			const auto word = duckdb::Load<uint64_t>(src + bit / 8);
			const auto expanded = ExpandWord<WIDTH, lane_bits, fields / 2>((word >> (bit % 8)) & packed_mask);
			if constexpr (ADD_PACKED_FRAME) {
				constexpr uint64_t ones = UINT64_MAX / ((UINT64_C(1) << lane_bits) - 1);
				constexpr uint64_t top_bit = UINT64_C(1) << (lane_bits - 1);
				// Adding the low frame bits cannot carry into the next lane.
				const auto add = (frame & (top_bit - 1)) * ones;
				const auto flip = (frame & top_bit) * ones;
				words[n] = (expanded + add) ^ flip;
			} else {
				words[n] = expanded;
			}
		}
		if constexpr (ADD_PACKED_FRAME) {
			std::memcpy(dst, words, sizeof(words));
		} else {
			Lane values[rows];
			std::memcpy(values, words, sizeof(values));
			for (unsigned n = 0; n < rows; n++) {
				dst[n] = T(values[n] + frame);
			}
		}
	};
	const auto count = groups * BITPACKING_GROUP_SIZE;
	const auto packets = count / rows;
	for (std::size_t i = 0; i + 1 < packets; i++) {
		unpack(in + i * stride, out + i * rows);
	}
	// Pad the last full packet for word loads. Decode a trailing 32-row group at its exact size.
	if (packets != 0) {
		uint8_t tail[stride + sizeof(uint64_t)] = {};
		std::memcpy(tail, in + (packets - 1) * stride, stride);
		unpack(tail, out + (packets - 1) * rows);
	}
	if constexpr (rows > BITPACKING_GROUP_SIZE) {
		if (groups % 2 != 0) {
			UnpackBlock<WIDTH>(in + packets * stride, out + packets * rows, frame,
			                   std::make_index_sequence<BITPACKING_GROUP_SIZE> {});
		}
	}
}

template <uint32_t WIDTH, class T>
static inline void UnpackByteWindows(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                                     std::size_t groups, T frame) {
	constexpr unsigned rows = 16;
	constexpr unsigned stride = rows * WIDTH / 8;
	using Lane = uint32_t;
	auto unpack = [&](const uint8_t *src, T *dst) {
		Lane values[rows];
		for (unsigned i = 0; i < rows; i++) {
			values[i] = duckdb::Load<Lane>(src + i * WIDTH / 8);
		}
		for (unsigned i = 0; i < rows; i++) {
			values[i] = Lane((values[i] >> (i * WIDTH % 8)) & Mask<WIDTH>());
		}
		for (unsigned i = 0; i < rows; i++) {
			dst[i] = T(values[i] + frame);
		}
	};
	const auto packets = groups * (BITPACKING_GROUP_SIZE / rows);
	if (!packets) {
		return;
	}
	for (std::size_t i = 0; i + 1 < packets; i++) {
		unpack(in + i * stride, out + i * rows);
	}
	// The last unaligned load may extend beyond the packed buffer.
	uint8_t tail[stride + sizeof(Lane)] = {};
	std::memcpy(tail, in + (packets - 1) * stride, stride);
	unpack(tail, out + (packets - 1) * rows);
}

template <uint32_t WIDTH>
static inline void UnpackNarrowHalfwords(const uint8_t *DUCKDB_BITPACKING_RESTRICT in,
                                         uint16_t *DUCKDB_BITPACKING_RESTRICT out, std::size_t groups, uint16_t frame) {
	constexpr unsigned batch_groups = 8;
	constexpr unsigned batch_size = batch_groups * BITPACKING_GROUP_SIZE;
	while (groups >= batch_groups) {
		uint8_t residuals[batch_size];
		if constexpr (WIDTH == 3) {
			UnpackByteTable<WIDTH, 4>(in, residuals, batch_groups, uint8_t(0));
		} else {
			UnpackIntegerWords<WIDTH>(in, residuals, batch_groups, uint8_t(0));
		}
		for (unsigned i = 0; i < batch_size; i++) {
			out[i] = uint16_t(frame + residuals[i]);
		}
		in += batch_size * WIDTH / 8;
		out += batch_size;
		groups -= batch_groups;
	}
	if (groups != 0) {
		UnpackIntegerWords<WIDTH>(in, out, groups, frame);
	}
}

static inline void UnpackThreeByteIntegers(const uint8_t *DUCKDB_BITPACKING_RESTRICT in,
                                           uint32_t *DUCKDB_BITPACKING_RESTRICT out, std::size_t groups,
                                           uint32_t frame) {
	for (std::size_t group = 0; group < groups; group++) {
		const auto packed = in + group * BITPACKING_GROUP_SIZE * 3;
		uint8_t expanded[BITPACKING_GROUP_SIZE * 4];
		for (unsigned i = 0; i < BITPACKING_GROUP_SIZE; i++) {
			expanded[4 * i] = packed[3 * i];
			expanded[4 * i + 1] = packed[3 * i + 1];
			expanded[4 * i + 2] = packed[3 * i + 2];
			expanded[4 * i + 3] = 0;
		}
		uint32_t values[BITPACKING_GROUP_SIZE];
		std::memcpy(values, expanded, sizeof(values));
		for (unsigned i = 0; i < BITPACKING_GROUP_SIZE; i++) {
			out[group * BITPACKING_GROUP_SIZE + i] = values[i] + frame;
		}
	}
}

template <uint32_t WIDTH, class T>
static inline void UnpackBuffer(const uint8_t *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                                std::size_t groups, T frame) {
	constexpr bool FULL_WIDTH_NATIVE = WIDTH == 8 * sizeof(T) && (!DUCKDB_IS_BIG_ENDIAN || sizeof(T) <= 4);
	constexpr bool CAN_WIDEN = !DUCKDB_IS_BIG_ENDIAN && (WIDTH == 8 || WIDTH == 16 || WIDTH == 32);
	const auto count = groups * BITPACKING_GROUP_SIZE;
	if constexpr (WIDTH == 0) {
		std::fill_n(out, count, frame);
	} else if constexpr (FULL_WIDTH_NATIVE || CAN_WIDEN) {
		if constexpr (FULL_WIDTH_NATIVE) {
			if (frame == 0 && count != 0) {
				std::memcpy(out, in, count * sizeof(T));
				return;
			}
		}
		for (std::size_t i = 0; i < count; i++) {
			T value = 0;
			std::memcpy(&value, in + i * (WIDTH / 8), WIDTH / 8);
			out[i] = T(value + frame);
		}
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && ((sizeof(T) == 1 && WIDTH <= 3) || (sizeof(T) == 2 && WIDTH == 1))) {
		UnpackByteTable<WIDTH, WIDTH == 1 ? 8 : 4>(in, out, groups, frame);
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && sizeof(T) == 2 && (WIDTH == 3 || WIDTH == 7)) {
		UnpackNarrowHalfwords<WIDTH>(in, out, groups, frame);
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && sizeof(T) == 4 && WIDTH == 24) {
		UnpackThreeByteIntegers(in, out, groups, frame);
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && sizeof(T) == 4 && WIDTH == 21) {
		UnpackIntegerWords<WIDTH>(in, out, groups, frame);
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && WIDTH >= 17 && WIDTH <= 24) {
		UnpackByteWindows<WIDTH>(in, out, groups, frame);
	} else if constexpr (!DUCKDB_IS_BIG_ENDIAN && WIDTH < 16 && (sizeof(T) <= 4 || WIDTH >= 7)) {
		UnpackIntegerWords<WIDTH>(in, out, groups, frame);
	} else {
		for (std::size_t group = 0; group < groups; group++) {
			UnpackBlock<WIDTH>(in + group * WIDTH * sizeof(uint32_t), out + group * BITPACKING_GROUP_SIZE, frame,
			                   std::make_index_sequence<BITPACKING_GROUP_SIZE> {});
		}
	}
}

template <uint32_t WIDTH, class T, std::size_t INDEX>
static inline void PackValue(const T *DUCKDB_BITPACKING_RESTRICT in, uint8_t *DUCKDB_BITPACKING_RESTRICT out) {
	using Word = PackedWord<T>;
	constexpr uint32_t WORD_BITS = sizeof(Word) * 8;
	constexpr auto SHIFT = (INDEX * WIDTH) % WORD_BITS;
	auto word = out + (INDEX * WIDTH / WORD_BITS) * sizeof(Word);
	const uint64_t value = in[INDEX] & Mask<WIDTH>();
	Word first = Word(value << SHIFT);
	if constexpr (SHIFT != 0) {
		first |= duckdb::Load<Word>(word);
	}
	duckdb::Store<Word>(first, word);
	if constexpr (SHIFT + WIDTH > WORD_BITS) {
		duckdb::Store<Word>(Word(value >> (WORD_BITS - SHIFT)), word + sizeof(Word));
	}
	if constexpr (SHIFT + WIDTH > 2 * WORD_BITS) {
		duckdb::Store<Word>(Word(value >> (2 * WORD_BITS - SHIFT)), word + 2 * sizeof(Word));
	}
}

template <uint32_t WIDTH, class T, std::size_t... I>
static inline void PackBlock(const T *DUCKDB_BITPACKING_RESTRICT in, uint8_t *DUCKDB_BITPACKING_RESTRICT out,
                             std::index_sequence<I...>) {
	if constexpr (WIDTH == 8 * sizeof(T) && (!DUCKDB_IS_BIG_ENDIAN || sizeof(T) == sizeof(PackedWord<T>))) {
		std::memcpy(out, in, BITPACKING_GROUP_SIZE * sizeof(T));
	} else if constexpr (WIDTH != 0) {
		(PackValue<WIDTH, T, I>(in, out), ...);
	}
}

template <uint32_t WIDTH, class T>
static inline void PackBuffer(const T *DUCKDB_BITPACKING_RESTRICT in, uint8_t *DUCKDB_BITPACKING_RESTRICT out,
                              std::size_t groups) {
	for (std::size_t group = 0; group < groups; group++) {
		PackBlock<WIDTH>(in + group * BITPACKING_GROUP_SIZE, out + group * WIDTH * sizeof(uint32_t),
		                 std::make_index_sequence<BITPACKING_GROUP_SIZE> {});
	}
}

template <class FUNC, std::size_t... W>
static inline bool DispatchWidthImpl(uint32_t width, FUNC &&func, std::index_sequence<W...>) {
	return ((width == W && (func(std::integral_constant<uint32_t, uint32_t(W)> {}), true)) || ...);
}
template <uint32_t MAX_WIDTH, class FUNC>
static inline void DispatchWidth(uint32_t width, FUNC &&func) {
	if (!DispatchWidthImpl(width, std::forward<FUNC>(func), std::make_index_sequence<MAX_WIDTH + 1> {})) {
		throw std::logic_error("Invalid bit width for bitpacking");
	}
}

} // namespace internal
//! Route a runtime width to T's compile-time kernel; false for types with no fast path (hugeint).
template <class T, class FUNC>
static inline bool DispatchIntegral(const uint32_t bit, FUNC &&func) {
	if constexpr (std::is_integral<T>::value && !std::is_same<T, bool>::value) {
		using U = typename std::make_unsigned<T>::type;
		internal::DispatchWidth<sizeof(T) * 8>(bit, [&](auto width) { func(width, U {}); });
		return true;
	} else {
		return false;
	}
}
template <class T>
inline bool TryFastPack(const T *DUCKDB_BITPACKING_RESTRICT in, void *DUCKDB_BITPACKING_RESTRICT out,
                        const uint32_t bit, const std::size_t groups) {
	return DispatchIntegral<T>(bit, [&](auto width, auto u) {
		internal::PackBuffer<decltype(width)::value>(reinterpret_cast<const decltype(u) *>(in),
		                                             static_cast<uint8_t *>(out), groups);
	});
}
template <class T>
inline bool TryFastUnpack(const void *DUCKDB_BITPACKING_RESTRICT in, T *DUCKDB_BITPACKING_RESTRICT out,
                          const uint32_t bit, const std::size_t groups, const T frame = 0) {
	return DispatchIntegral<T>(bit, [&](auto width, auto u) {
		using U = decltype(u);
		internal::UnpackBuffer<decltype(width)::value>(static_cast<const uint8_t *>(in), reinterpret_cast<U *>(out),
		                                               groups, static_cast<U>(frame));
	});
}

} // namespace duckdb_bitpacking

#undef DUCKDB_BITPACKING_RESTRICT

namespace duckdb {

using bitpacking_width_t = uint8_t;

struct HugeIntPacker {
	static void Pack(const uhugeint_t *__restrict in, uint32_t *__restrict out, bitpacking_width_t width);
	static void Unpack(const uint32_t *__restrict in, uhugeint_t *__restrict out, bitpacking_width_t width);
};

class BitpackingPrimitives {
public:
	static constexpr const idx_t BITPACKING_ALGORITHM_GROUP_SIZE = 32;
	static constexpr const idx_t BITPACKING_HEADER_SIZE = sizeof(uint64_t);
	static constexpr const bool BYTE_ALIGNED = false;

	// Adds the frame of reference to count values, wrapping through the unsigned type
	template <class T, class T_U = typename MakeUnsigned<T>::type>
	inline static void ApplyFrameOfReference(T *dst, T frame_of_reference, idx_t count) {
		if (!frame_of_reference) {
			return;
		}
		for (idx_t i = 0; i < count; i++) {
			reinterpret_cast<T_U *>(dst)[i] += static_cast<T_U>(frame_of_reference);
		}
	}
	// To ensure enough data is available, use GetRequiredSize() to determine the correct size for dst buffer
	template <class T, bool ASSUME_INPUT_ALIGNED = false>
	inline static void PackBuffer(data_ptr_t dst, T *src, idx_t count, bitpacking_width_t width) {
		idx_t misaligned_count = 0;
		if (!ASSUME_INPUT_ALIGNED) { // input should be aligned to BITPACKING_ALGORITHM_GROUP_SIZE for good performance.
			misaligned_count = count % BITPACKING_ALGORITHM_GROUP_SIZE;
			count -= misaligned_count;
		}
		const auto groups = static_cast<std::size_t>(count / BITPACKING_ALGORITHM_GROUP_SIZE);
		if (!duckdb_bitpacking::TryFastPack<T>(src, dst, static_cast<uint32_t>(width), groups)) {
			if (!std::is_same<T, hugeint_t>::value && !std::is_same<T, uhugeint_t>::value) {
				throw InternalException("Unsupported type for bitpacking");
			}
			for (std::size_t group = 0; group < groups; group++) {
				HugeIntPacker::Pack(reinterpret_cast<const uhugeint_t *>(src) + group * BITPACKING_ALGORITHM_GROUP_SIZE,
				                    reinterpret_cast<uint32_t *>(dst) + group * width, width);
			}
		}
		// If the input was not aligned, pack the leftover values via a zero-padded group.
		if (misaligned_count) {
			T tmp_buffer[BITPACKING_ALGORITHM_GROUP_SIZE] = {0};
			memcpy(tmp_buffer, src + count, misaligned_count * sizeof(T));
			PackBuffer<T, true>(dst + (count * width) / 8, tmp_buffer, BITPACKING_ALGORITHM_GROUP_SIZE, width);
		}
	}

	// Packs one complete algorithm group.
	template <class T>
	inline static void PackBlock(data_ptr_t dst, T *src, bitpacking_width_t width) {
		PackBuffer<T, true>(dst, src, BITPACKING_ALGORITHM_GROUP_SIZE, width);
	}

	template <class T>
	inline static void UnPackBuffer(data_ptr_t dst, const_data_ptr_t src, idx_t count, bitpacking_width_t width,
	                                bool skip_sign_extension = false) {
		const auto rounded_count = RoundUpToAlgorithmGroupSize(count);
		UnPackBufferWithFrame<T>(dst, src, rounded_count, width, T(0));
		if (NumericLimits<T>::IsSigned() && !skip_sign_extension && width > 0 && width < sizeof(T) * 8) {
			SignExtend<T>(dst, width, rounded_count);
		}
	}

	// Unpacks a block of BITPACKING_ALGORITHM_GROUP_SIZE values
	template <class T>
	inline static void UnPackBlock(data_ptr_t dst, const_data_ptr_t src, bitpacking_width_t width,
	                               bool skip_sign_extension = false) {
		return UnPackBuffer<T>(dst, src, BITPACKING_ALGORITHM_GROUP_SIZE, width, skip_sign_extension);
	}

	// Unpacks unsigned residuals of any integral width and adds the frame inline
	template <class T>
	inline static void UnPackBufferWithFrame(data_ptr_t dst, const_data_ptr_t src, idx_t count,
	                                         bitpacking_width_t width, T frame) {
		D_ASSERT(count % BITPACKING_ALGORITHM_GROUP_SIZE == 0);
		const auto groups = count / BITPACKING_ALGORITHM_GROUP_SIZE;
		if (!duckdb_bitpacking::TryFastUnpack<T>(src, reinterpret_cast<T *>(dst), static_cast<uint32_t>(width), groups,
		                                         frame)) {
			if constexpr (std::is_same<T, hugeint_t>::value || std::is_same<T, uhugeint_t>::value) {
				for (std::size_t group = 0; group < groups; group++) {
					HugeIntPacker::Unpack(reinterpret_cast<const uint32_t *>(src) + group * width,
					                      reinterpret_cast<uhugeint_t *>(dst) + group * BITPACKING_ALGORITHM_GROUP_SIZE,
					                      width);
				}
				ApplyFrameOfReference<T>(reinterpret_cast<T *>(dst), frame, count);
			} else {
				throw InternalException("Unsupported type for bitpacking");
			}
		}
	}

	// Calculates the minimum required number of bits per value that can store all values
	template <class T, bool is_signed = NumericLimits<T>::IsSigned()>
	inline static bitpacking_width_t MinimumBitWidth(T value) {
		return FindMinimumBitWidth<T, is_signed, BYTE_ALIGNED>(value, value);
	}

	// Calculates the minimum required number of bits per value that can store all values
	template <class T, bool is_signed = NumericLimits<T>::IsSigned()>
	inline static bitpacking_width_t MinimumBitWidth(T *values, idx_t count) {
		return FindMinimumBitWidth<T, is_signed, BYTE_ALIGNED>(values, count);
	}

	// Calculates the minimum required number of bits per value that can store all values,
	// given a predetermined minimum and maximum value of the buffer
	template <class T, bool is_signed = NumericLimits<T>::IsSigned()>
	inline static bitpacking_width_t MinimumBitWidth(T minimum, T maximum) {
		return FindMinimumBitWidth<T, is_signed, BYTE_ALIGNED>(minimum, maximum);
	}

	inline static idx_t GetRequiredSize(idx_t count, bitpacking_width_t width) {
		count = RoundUpToAlgorithmGroupSize(count);
		return ((count * width) / 8);
	}

	template <class T>
	inline static T RoundUpToAlgorithmGroupSize(T num_to_round) {
		int remainder = num_to_round % BITPACKING_ALGORITHM_GROUP_SIZE;
		if (remainder == 0) {
			return num_to_round;
		}

		return num_to_round + BITPACKING_ALGORITHM_GROUP_SIZE - NumericCast<idx_t>(remainder);
	}

private:
	template <class T, bool is_signed, bool round_to_next_byte = false>
	static bitpacking_width_t FindMinimumBitWidth(T *values, idx_t count) {
		T min_value = values[0];
		T max_value = values[0];

		for (idx_t i = 1; i < count; i++) {
			if (values[i] > max_value) {
				max_value = values[i];
			}

			if (is_signed) {
				if (values[i] < min_value) {
					min_value = values[i];
				}
			}
		}

		return FindMinimumBitWidth<T, is_signed, round_to_next_byte>(min_value, max_value);
	}

	template <class T, bool is_signed, bool round_to_next_byte = false>
	static bitpacking_width_t FindMinimumBitWidth(T min_value, T max_value) {
		bitpacking_width_t bitwidth;
		T value;

		if (is_signed) {
			if (min_value == NumericLimits<T>::Minimum()) {
				// handle special case of the minimal value, as it cannot be negated like all other values.
				return sizeof(T) * 8;
			} else {
				value = MaxValue((T)-min_value, max_value);
			}
		} else {
			value = max_value;
		}

		if (value == 0) {
			return 0;
		}

		if (is_signed) {
			bitwidth = 1;
		} else {
			bitwidth = 0;
		}

		while (value) {
			bitwidth++;
			value >>= 1;
		}

		bitwidth = GetEffectiveWidth<T>(bitwidth);

		// Assert results are correct
#ifdef DEBUG
		if (bitwidth < sizeof(T) * 8 && bitwidth != 0) {
			if (is_signed) {
				D_ASSERT(max_value <= (T(1) << (bitwidth - 1)) - 1);
				// D_ASSERT(min_value >= (T(-1) * ((T(1) << (bitwidth - 1)) - 1) - 1));
			} else {
				D_ASSERT(max_value <= (T(1) << (bitwidth)) - 1);
			}
		}
#endif
		if (round_to_next_byte) {
			return (bitwidth / 8 + (bitwidth % 8 != 0)) * 8;
		}
		return bitwidth;
	}

	// Sign bit extension
	template <class T, class T_U = typename MakeUnsigned<T>::type>
	static void SignExtend(data_ptr_t dst, bitpacking_width_t width, idx_t count) {
		T const mask = UnsafeNumericCast<T>(T_U(1) << (width - 1));
		for (idx_t i = 0; i < count; ++i) {
			T value = Load<T>(dst + i * sizeof(T));
			value = UnsafeNumericCast<T>(T_U(value) & ((T_U(1) << width) - T_U(1)));
			T result = (value ^ mask) - mask;
			Store(result, dst + i * sizeof(T));
		}
	}

	// Prevent compression at widths that are ineffective
	template <class T>
	static bitpacking_width_t GetEffectiveWidth(bitpacking_width_t width) {
		bitpacking_width_t bits_of_type = sizeof(T) * 8;
		bitpacking_width_t type_size = sizeof(T);
		if (width + type_size > bits_of_type) {
			return bits_of_type;
		}
		return width;
	}
};

} // namespace duckdb
