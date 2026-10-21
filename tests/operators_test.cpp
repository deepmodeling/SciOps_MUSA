#include "sciops/operators.hpp"
#include <cassert>
#include <stdexcept>
int main(){ sciops::Matrix a(2,3),b(3,2); a(0,0)=1;a(0,1)=2;a(0,2)=3;a(1,0)=4;a(1,1)=5;a(1,2)=6; b(0,0)=7;b(0,1)=8;b(1,0)=9;b(1,1)=10;b(2,0)=11;b(2,1)=12; auto c=sciops::gemm(a,b); assert(c.rows==2&&c.cols==2&&c(0,0)==58&&c(1,1)==154); assert(sciops::axpy(2.0,{1,2,3},{4,5,6})==std::vector<double>({6,9,12})); bool threw=false; try{sciops::gemm(a,sciops::Matrix(4,1));}catch(const std::invalid_argument&){threw=true;} assert(threw); }
