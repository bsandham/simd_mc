// Reproduce with: g++ -std=c++23 -O3 -march=native -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/structured_benchmark.cpp -o /tmp/structured_benchmark
#include <simd_mc/structured/engine.hpp>
#include <simd_mc/structured/products.hpp>
#include <algorithm>
#include <chrono>
#include <charconv>
#include <string_view>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace simd_mc::structured;
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    auto parse = [](const char* input, size_t& value) {
        const std::string_view s(input);
        const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
        return result.ec == std::errc{} && result.ptr == s.data() + s.size();
    };
    size_t paths = 100000, repeat_count = 30;
    if (argc > 3 || (argc > 1 && !parse(argv[1], paths)) ||
        (argc > 2 && !parse(argv[2], repeat_count)) ||
        paths < 2 || paths > 100000000 || repeat_count < 1 || repeat_count > 10000) {
        std::fprintf(stderr, "usage: %s [paths 2..100000000] [repeats 1..10000]\n", argv[0]);
        return 1;
    }
    const int repeats = static_cast<int>(repeat_count);
    Market m{{100,100},{0.2,0.2},{0,0},{{1,0.5},{0.5,1}},0.05};
    std::vector<Rainbow> products;
    for (int i=0;i<8;++i) products.emplace_back(RainbowTerms{{100,100},1,1,1.0+0.01*i,100,true,true});
    std::vector<Phoenix> phoenix;
    for (int i=0;i<8;++i) phoenix.emplace_back(PhoenixTerms{{100,100},{0.25,0.5,0.75,1},{0.25,0.5,0.75,1},{0.7,0.7,0.7,0.7},{0.02,0.02,0.02,0.02},{1.0+0.01*i,1.0+0.01*i,1.0+0.01*i,1.0+0.01*i},100,0.6,true});
    auto run = [&]<class P>(const char* name, const std::vector<P>& all, size_t count, bool shared) {
        std::vector<P> p(all.begin(),all.begin()+count);
        std::vector<double> durations;
        std::vector<QuoteResult> result;
        for(int iteration=-1;iteration<repeats;++iteration) {
            auto start=Clock::now();
            if(shared) result=scalar::price(m,p,paths,42,1);
            else { result.clear(); for(const auto& item:p) result.push_back(scalar::price(m,std::vector<P>{item},paths,42,1)[0]); }
            auto stop=Clock::now();
            if(iteration>=0) durations.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
        }
        std::sort(durations.begin(),durations.end());
        std::printf("%s,%zu,%s,%zu,%d,%.6f,%.6f",name,count,shared?"shared":"separate",paths,repeats,(durations[(repeats-1)/2]+durations[repeats/2])/2,durations[static_cast<size_t>(std::ceil(0.95*repeats))-1]);
        for(const auto& x:result) std::printf(",%.9f,%.9f,%.9f,%.9f",x.mean,x.std_error,x.difference,x.difference_std_error);
        std::puts("");
    };
    std::puts("product,count,mode,paths,repeats,p50_ms,p95_ms,then_per_quote_mean_se_difference_paired_se");
    for(size_t n:{size_t(1),size_t(8)}) for(bool shared:{true,false}) {run("rainbow",products,n,shared);run("phoenix",phoenix,n,shared);}
}
