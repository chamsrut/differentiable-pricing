#pragma once

#include <immintrin.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

// Small vector layer on top of the GCC/Clang vector extensions. Linux x86-64 only.
namespace dp::fast {

// True in the build whose results are identical on every machine. The generator requires it.
#if defined(DP_FAST_PORTABLE)
#if defined(__AVX512F__) || defined(__FAST_MATH__)
#error "the portable build must not use AVX-512 or fast math: results would depend on the build"
#endif
inline constexpr bool portable = true;
#else
inline constexpr bool portable = false;
#endif

// Doubles handled by one instruction: always four in the portable build.
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define DP_FAST_AVX512 1
inline constexpr int lanes = 8;
#else
inline constexpr int lanes = 4;
#endif

using Vd __attribute__((vector_size(8 * lanes))) = double;
using Vi __attribute__((vector_size(8 * lanes))) = std::int64_t;

template <class V>
inline constexpr int width = static_cast<int>(sizeof(V) / sizeof(double));

[[nodiscard]] inline Vd load(const double* const source) {
    Vd result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

inline void store(double* const target, const Vd value) {
    std::memcpy(target, &value, sizeof(value));
}

template <class V>
[[nodiscard]] inline V constant(const double value) {
    return V{} + value;
}

[[nodiscard]] inline std::int64_t bits(const double value) {
    return std::bit_cast<std::int64_t>(value);
}
[[nodiscard]] inline Vi bits(const Vd value) { return std::bit_cast<Vi>(value); }
[[nodiscard]] inline double from_bits(const std::int64_t value) {
    return std::bit_cast<double>(value);
}
[[nodiscard]] inline Vd from_bits(const Vi value) { return std::bit_cast<Vd>(value); }

template <class V>
[[nodiscard]] inline V maximum(const V left, const V right) {
    return left > right ? left : right;
}
template <class V>
[[nodiscard]] inline V minimum(const V left, const V right) {
    return left < right ? left : right;
}

// IEEE square roots are exact to the last bit, so these need no code of our own.
[[nodiscard]] inline double square_root(const double value) {
    return _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set1_pd(value)));
}
[[nodiscard]] inline Vd square_root(const Vd value) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Vd>(_mm512_sqrt_pd(std::bit_cast<__m512d>(value)));
#elif defined(__AVX__)
    return std::bit_cast<Vd>(_mm256_sqrt_pd(std::bit_cast<__m256d>(value)));
#else
    Vd result;
    for (int lane = 0; lane < lanes; ++lane) {
        result[lane] = square_root(value[lane]);
    }
    return result;
#endif
}

// Sum of the lanes, always in the same order.
[[nodiscard]] inline double sum(const Vd value) {
    double partial[lanes];
    std::memcpy(partial, &value, sizeof(value));
    for (int size = lanes / 2; size >= 1; size /= 2) {
        for (int index = 0; index < size; ++index) {
            partial[index] += partial[index + size];
        }
    }
    return partial[0];
}

template <class T>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U>&) {}
    [[nodiscard]] T* allocate(const std::size_t count) {
        return static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t{64}));
    }
    void deallocate(T* const pointer, std::size_t) {
        ::operator delete(pointer, std::align_val_t{64});
    }
    template <class U>
    bool operator==(const AlignedAllocator<U>&) const {
        return true;
    }
};

using AlignedDoubles = std::vector<double, AlignedAllocator<double>>;

// Treat denormal numbers as zero while this object lives. Deep out-of-the-money nodes otherwise
// make a large tree almost twice as slow without changing its price.
class FlushDenormals {
   public:
    FlushDenormals() : saved_(_mm_getcsr()) { _mm_setcsr(saved_ | 0x8040U); }
    ~FlushDenormals() { _mm_setcsr(saved_); }
    FlushDenormals(const FlushDenormals&) = delete;
    FlushDenormals& operator=(const FlushDenormals&) = delete;

   private:
    unsigned int saved_;
};

}  // namespace dp::fast
