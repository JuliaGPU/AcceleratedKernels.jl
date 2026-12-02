import AcceleratedKernels as AK
using Random
using BenchmarkTools

N = 1_000_000
TestType = Float64

x = Vector{TestType}(undef, N)


println("Random.rand!, $N-element Vector{$TestType}")
display(@benchmark rand!(x))

println("AK.rand!, $N-element Vector{$TestType}")
display(@benchmark AK.rand!(x))
