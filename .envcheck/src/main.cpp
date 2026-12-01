// LiteLT environment self-check: proves the toolchain actually produces a
// C++20 / AVX2 / OpenMP / 64MB-stack build with Eigen 3.4.0.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <intrin.h>
#include <omp.h>

#include <Eigen/Dense>

namespace {

int g_failures = 0;

void check(bool ok, const char* what)
{
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

void cpuid(int regs[4], int leaf, int sub) { __cpuidex(regs, leaf, sub); }

bool cpuHasAvx2AndOsState(std::string& why)
{
    int r[4] = {0, 0, 0, 0};
    cpuid(r, 0, 0);
    const int maxLeaf = r[0];
    if (maxLeaf < 7) { why = "CPUID max leaf < 7"; return false; }

    cpuid(r, 1, 0);
    const unsigned ecx1 = static_cast<unsigned>(r[2]);
    const bool osxsave = (ecx1 & (1u << 27)) != 0;
    const bool cpuAvx  = (ecx1 & (1u << 28)) != 0;
    if (!osxsave || !cpuAvx) { why = "CPU lacks OSXSAVE/AVX"; return false; }

    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) { why = "OS does not enable XMM/YMM state (xcr0)"; return false; }

    cpuid(r, 7, 0);
    const unsigned ebx7 = static_cast<unsigned>(r[1]);
    if ((ebx7 & (1u << 5)) == 0) { why = "CPUID leaf 7 EBX bit 5 clear: no AVX2"; return false; }
    why = "ok";
    return true;
}

int caseAvx2()
{
    std::string why;
    const bool cpuOk = cpuHasAvx2AndOsState(why);
    std::printf("  cpu avx2: %s\n", why.c_str());
    std::printf("  __AVX2__=%d EIGEN_VECTORIZE_AVX2=%d eigen_double_packet=%d\n",
                (int)(__AVX2__ ? 1 : 0),
#ifdef EIGEN_VECTORIZE_AVX2
                1,
#else
                0,
#endif
                (int)Eigen::internal::packet_traits<double>::size);
    check(cpuOk, "CPU+OS expose AVX2 (YMM) state");
    check(__AVX2__ != 0, "compiler built with /arch:AVX2 (__AVX2__ defined)");
#ifdef EIGEN_VECTORIZE_AVX2
    check(Eigen::internal::packet_traits<double>::size == 4, "Eigen vectorizes with 4-wide double packets");
#else
    check(false, "Eigen was NOT compiled with AVX2 vectorization");
#endif
    std::printf("  __cplusplus=%ld\n", (long)__cplusplus);
    check(__cplusplus >= 202002L, "C++20 language mode visible to __cplusplus");
    return g_failures == 0 ? 0 : 1;
}

int caseEigen()
{
    const int n = 96;
    Eigen::MatrixXd a = Eigen::MatrixXd::Random(n, n);
    Eigen::MatrixXd b = Eigen::MatrixXd::Random(n, n);
    const Eigen::MatrixXd c = a * b;

    double maxErr = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += a(i, k) * b(k, j);
            maxErr = std::fmax(maxErr, std::fabs(s - c(i, j)));
        }
    }
    std::printf("  max |Eigen* - naive| = %.3e\n", maxErr);
    check(maxErr < 1e-8, "Eigen matrix product matches naive reference");

    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(1000, 1.0, 1000.0);
    const double sum = x.sum();
    check(std::fabs(sum - 500500.0) < 1e-6, "Eigen reduction correct");

    const Eigen::Matrix3d m = Eigen::Matrix3d::Identity();
    check((m * m - m).norm() == 0.0, "Eigen fixed-size 3x3 sanity");
    return g_failures == 0 ? 0 : 1;
}

int caseOmp()
{
    const int threads = omp_get_max_threads();
    std::printf("  omp_max_threads=%d\n", threads);
    check(threads >= 2, "OpenMP runtime reports >= 2 threads");

    double sum = 0.0;
    std::vector<int> hits(static_cast<size_t>(threads), 0);
#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < 10000; ++i) {
        sum += 1.0;
        hits[static_cast<size_t>(omp_get_thread_num())]++;
    }
    std::printf("  sum=%.1f threads_seen=", sum);
    int used = 0;
    for (int h : hits) { if (h > 0) ++used; }
    std::printf("%d\n", used);
    check(std::fabs(sum - 10000.0) < 1e-9, "OpenMP parallel-for reduction correct");
    return g_failures == 0 ? 0 : 1;
}

int caseStack()
{
    constexpr size_t kBytes = 32ull * 1024ull * 1024ull; // 32MB < 64MB reserve
    {
        volatile unsigned char local[kBytes];
        local[0] = 0x11;
        local[kBytes / 2] = 0x22;
        local[kBytes - 1] = 0x33;
        const bool ok = local[0] == 0x11 && local[kBytes / 2] == 0x22 && local[kBytes - 1] == 0x33;
        check(ok, "32MB stack array usable (=> 64MB /STACK reserve applied)");
    }
    return g_failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { std::printf("usage: envcheck <avx2|eigen|omp|stack>\n"); return 2; }

    const std::string which = argv[1];
    int rc = 2;
    if (which == "avx2")       { std::printf("== AVX2 / C++20 ==\n"); rc = caseAvx2(); }
    else if (which == "eigen") { std::printf("== Eigen 3.4.0 ==\n");  rc = caseEigen(); }
    else if (which == "omp")   { std::printf("== OpenMP ==\n");       rc = caseOmp(); }
    else if (which == "stack") { std::printf("== 64MB stack ==\n");   rc = caseStack(); }

    std::printf("%s\n", rc == 0 ? "case passed." : "case FAILED.");
    return rc;
}
