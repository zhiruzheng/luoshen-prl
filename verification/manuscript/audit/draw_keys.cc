#include <vector>
#include <cstdint>
#include <iostream>
#include <algorithm>
#include <random>
#include <utility>
#include <limits>
#include <stdexcept>
#include <set>
#include <array>
#include <map>
constexpr int kHcalNPhi=72;
struct PileupOverlay{std::vector<std::pair<size_t,int>> draws;};
// Same call order and distributions as the stock driver. Compiler/library matter.
PileupOverlay samplePileupOverlay(double mu_mean,size_t lib_size,std::mt19937_64& rng) {
    PileupOverlay ov;
    if(mu_mean<=0.0||lib_size==0)return ov;
    std::poisson_distribution<int> pois(mu_mean);
    std::uniform_int_distribution<size_t> u_idx(0,lib_size-1);
    std::uniform_int_distribution<int> u_phi(0,kHcalNPhi-1);
    int n_pu=pois(rng);ov.draws.reserve(n_pu);
    for(int i=0;i<n_pu;++i)ov.draws.emplace_back(u_idx(rng),u_phi(rng));
    return ov;
}
int main(){
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    uint32_t a,b,n;
    while(std::cin>>a>>b>>n){
        uint64_t seed=uint64_t(a)|(uint64_t(b)<<32);
        std::mt19937_64 rng(seed);
        auto ov=samplePileupOverlay(n,20000,rng);
        std::vector<uint32_t> buf;buf.push_back(ov.draws.size());
        for(auto [slot,rot]:ov.draws)buf.push_back((slot<<8)|rot);
        std::cout.write(reinterpret_cast<char*>(buf.data()),4*buf.size());
    }
    return !std::cout.good();
}
