// g++ -std=c++23 -O3 -mavx2 -mfma -ffast-math -fopenmp -Isrc -Ibuild/_deps/simd_mc_sobol-src/src benchmarks/current_comparison.cpp -o /tmp/current_comparison
// taskset -c <cpu> /tmp/current_comparison 100000 30
#include <simd_mc/simd_mc.hpp>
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
    auto parse = [](const char* arg, size_t& value) {
        std::string_view s(arg);
        auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    size_t paths = 100000, repeat_count = 30;
    if (argc > 3 || (argc > 1 && !parse(argv[1], paths)) ||
        (argc > 2 && !parse(argv[2], repeat_count)) || paths < 2 ||
        paths > 100000000 || repeat_count < 1 || repeat_count > 10000) {
        std::fprintf(stderr, "usage: %s [paths 2..100000000] [repeats 1..10000]\n", argv[0]);
        return 1;
    }
    const int repeats = static_cast<int>(repeat_count);
    Market m{{100,100},{0.2,0.2},{0,0},{{1,0.5},{0.5,1}},0.05};
    std::vector<RainbowTerms> rt;
    std::vector<PhoenixTerms> pt;
    std::vector<Rainbow> r;
    std::vector<Phoenix> p;
    for (int i=0;i<8;++i) {
        rt.push_back({{100,100},1,1,1.0+0.01*i,100,true,true});
        pt.push_back({{100,100},{0.25,0.5,0.75,1},{0.25,0.5,0.75,1},{0.7,0.7,0.7,0.7},{0.02,0.02,0.02,0.02},{1.0+0.01*i,1.0+0.01*i,1.0+0.01*i,1.0+0.01*i},100,0.6,true});
        r.emplace_back(rt.back()); p.emplace_back(pt.back());
    }
    auto measure = [&](const char* product, const char* engine, size_t n, auto fn) {
        std::vector<double> times; std::vector<QuoteResult> result;
        for(int i=-1;i<repeats;++i) {
            auto start=Clock::now(); result=fn(); auto stop=Clock::now();
            if(i>=0) times.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
        }
        std::sort(times.begin(),times.end());
        std::printf("%s,%s,%zu,%zu,%d,%.6f,%.6f",product,engine,n,paths,repeats,(times[(repeats-1)/2]+times[repeats/2])/2,times[static_cast<size_t>(std::ceil(.95*repeats))-1]);
        for(const auto& x:result) std::printf(",%.9f,%.9f,%.9f,%.9f",x.mean,x.std_error,x.difference,x.difference_std_error);
        std::puts("");
    };
    std::puts("product,engine,count,paths,repeats,p50_ms,p95_ms,then_per_quote_mean_se_difference_paired_se");
    for(size_t n:{size_t(1),size_t(8)}) {
        const std::vector<Rainbow> rr(r.begin(),r.begin()+n);
        const std::vector<Phoenix> pp(p.begin(),p.begin()+n);
        const std::vector<RainbowTerms> rrt(rt.begin(),rt.begin()+n);
        const std::vector<PhoenixTerms> ppt(pt.begin(),pt.begin()+n);
        measure("rainbow","scalar",n,[&]{return scalar::price(m,rr,paths,42,1);});
        measure("rainbow","simd",n,[&]{return simd::price_rainbow(m,rrt,paths,42,1);});
        measure("phoenix","scalar",n,[&]{return scalar::price(m,pp,paths,42,1);});
        measure("phoenix","simd",n,[&]{return simd::price_phoenix(m,ppt,paths,42,1);});
    }
}
