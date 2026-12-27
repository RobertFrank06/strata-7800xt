// The hyper-connection down step against an exact FP64 sum, with and without STRATA_PF_KSPLIT.  Build: hipcc with the flags of wmma_gemm.cu
// (ninja -C build-hip -t commands strata), linked with its object and stubs for the three hip_unsloth functions.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>
#include "prefill/wmma_gemm.h"
static uint16_t bf(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return u>>16;}
static float fb(uint16_t h){uint32_t u=(uint32_t)h<<16;float f;memcpy(&f,&u,4);return f;}
int main(int c,char**v){
  const int64_t K=8192,nd=256,ni=4,ldx=K+64; std::mt19937 g(7); std::normal_distribution<float> n;
  for(int64_t T:{64,65,90,118,128,129,200,300,676,1024,1500}){
    std::vector<uint16_t> X(T*ldx),D(nd*K),I(ni*K);
    std::vector<float> sc(K); for(auto&s:sc) s=std::exp(1.5f*n(g));
    for(int64_t t=0;t<T;++t)for(int64_t k=0;k<K;++k)X[t*ldx+k]=bf(n(g)*sc[k]);
    for(auto&x:D)x=bf(n(g)*.02f); for(auto&x:I)x=bf(n(g)*.02f);
    void *dx,*dd,*di,*lo,*in; hipMalloc(&dx,X.size()*2);hipMalloc(&dd,D.size()*2);hipMalloc(&di,I.size()*2);hipMalloc(&lo,T*nd*4);hipMalloc(&in,T*ni*4);
    hipMemcpy(dx,X.data(),X.size()*2,hipMemcpyHostToDevice);hipMemcpy(dd,D.data(),D.size()*2,hipMemcpyHostToDevice);hipMemcpy(di,I.data(),I.size()*2,hipMemcpyHostToDevice);
    bool ok=strata_pf_hcdown_bf16((uint16_t*)dx,ldx,(uint16_t*)dd,(uint16_t*)di,nd,ni,(float*)lo,(float*)in,T,K,nullptr); hipDeviceSynchronize();
    std::vector<float> L(T*nd),J(T*ni);hipMemcpy(L.data(),lo,L.size()*4,hipMemcpyDeviceToHost);hipMemcpy(J.data(),in,J.size()*4,hipMemcpyDeviceToHost);
    double e=0,r=0,mx=0; 
    #pragma omp parallel for reduction(+:e,r) reduction(max:mx)
    for(int64_t t=0;t<T;++t)for(int64_t q=0;q<nd+ni;++q){const uint16_t*w=q<nd?&D[q*K]:&I[(q-nd)*K];double s=0;for(int64_t k=0;k<K;++k)s+=(double)fb(X[t*ldx+k])*fb(w[k]);
      double y=q<nd?L[t*nd+q]:J[t*ni+q-nd];e+=(y-s)*(y-s);r+=s*s;mx=std::max(mx,std::fabs(y-s));}
    printf("T %4ld ok %d  relative error %.2e  worst %.2e\n",(long)T,ok,std::sqrt(e/r),mx);
    for(void*p:{dx,dd,di,lo,in})hipFree(p);
  }}
