#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "workloads/distribution_gen.hpp"

using namespace bench;

int main() {
    constexpr size_t kDomain = 10000;
    constexpr size_t kSamples = 500000;

    for (double alpha : {0.5, 0.99, 1.5}) {
        ZipfianGenerator gen(kDomain, alpha, 42);
        std::vector<uint64_t> counts(kDomain, 0);
        for (size_t i = 0; i < kSamples; ++i) {
            counts[gen.sample()]++;
        }

        // Empirical log-log slope over top 20 ranks should closely match -alpha
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        constexpr int kTop = 20;
        for (int r = 1; r <= kTop; ++r) {
            double x = std::log(static_cast<double>(r));
            double y = std::log(static_cast<double>(counts[r - 1] + 1));
            sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        double slope = (kTop * sxy - sx * sy) / (kTop * sxx - sx * sx);
        double err = std::abs(slope + alpha);
        std::cout << "alpha=" << alpha << " empirical_slope=" << slope << " err=" << err << "\n";
        assert(err < 0.08 && "Empirical Zipfian slope deviated too far from target alpha");
    }

    std::cout << "[PASS] Zipfian distribution slope tests\n";
    return 0;
}