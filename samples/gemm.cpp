#include "sciops/operators.hpp"
#include <iostream>
int main(){sciops::Matrix a(2,2),b(2,2);a(0,0)=1;a(0,1)=2;a(1,0)=3;a(1,1)=4;b(0,0)=5;b(0,1)=6;b(1,0)=7;b(1,1)=8;auto c=sciops::gemm(a,b);for(std::size_t i=0;i<c.rows;++i)std::cout<<c(i,0)<<" "<<c(i,1)<<"\n";}
