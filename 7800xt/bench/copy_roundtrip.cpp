#include "core/conversation_copy.hpp"
#include <cstdio>
#include <random>
int main(){ std::mt19937_64 g(3); const size_t M=80u<<20; std::vector<uint8_t> a(M+64),b(M+64); for(size_t i=0;i+8<=a.size();i+=8){uint64_t v=g();memcpy(&a[i],&v,8);} void*d=nullptr; if(cudaMalloc(&d,M+4096)!=cudaSuccess) return 2; int bad=0,n=0;
 for(size_t len:{size_t(8)<<20,(size_t(8)<<20)+1,size_t(62)<<20,(size_t(33)<<20)+12345,M}) for(size_t off:{0,1,777,4096}) for(size_t ho:{0,3}){ if(off+len>M+4096||ho+len>M+64) continue; std::fill(b.begin(),b.end(),0);
  auto t0=std::chrono::steady_clock::now(); bool e1=strata::core::conversation_detail::copy_nonblocking((uint8_t*)d+off,a.data()+ho,len)==cudaSuccess; auto t1=std::chrono::steady_clock::now(); bool e2=strata::core::conversation_detail::copy_nonblocking(b.data()+ho,(uint8_t*)d+off,len)==cudaSuccess; auto t2=std::chrono::steady_clock::now();
  ++n; if(!e1||!e2||memcmp(a.data()+ho,b.data()+ho,len)) ++bad; if(len==M&&!off&&!ho) printf("80 MB: to card %.1f ms, back %.1f ms\n",std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(t2-t1).count()); }
 printf("%d round trips, %d wrong\n",n,bad); return bad!=0; }
