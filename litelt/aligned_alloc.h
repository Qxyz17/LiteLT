// litelt/aligned_alloc.h
#pragma once
#include <cstddef>
#include <cstdlib>
#include <new>

namespace litelt {

template <typename T, std::size_t Alignment>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() noexcept = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        void* ptr = nullptr;
#if defined(_MSC_VER)
        ptr = _aligned_malloc(n * sizeof(T), Alignment);
        if (!ptr) throw std::bad_alloc();
#else
        if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0) throw std::bad_alloc();
#endif
        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, std::size_t) noexcept {
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        free(p);
#endif
    }

    template <class U> bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <class U> bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept { return false; }

    // 第二个模板参数是非类型参数，allocator_traits 无法自动 rebind，
    // 容器实例化（libstdc++/MSVC STL）依赖这个显式声明。
    template <class U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
};

}
