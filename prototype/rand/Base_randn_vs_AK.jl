import AcceleratedKernels as AK
using Random
using BenchmarkTools
using Metal

N = 1_000_000
TestType = Float32

x = Vector{TestType}(undef, N)

function AK_rand_fill(x_gpu)
    AK.randn!(x_gpu)
    AK.synchronize(AK.get_backend(x_gpu))
end

println("Random.randn!, $N-element Vector{$TestType}")
display(@benchmark randn!(x))

println("AK.randn!, $N-element Vector{$TestType}")
display(@benchmark AK.randn!(x))
