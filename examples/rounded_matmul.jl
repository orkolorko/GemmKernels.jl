using CUDA, GemmKernels
using BallArithmetic
using BenchmarkTools
using LinearAlgebra
using Printf

# Verified matrix product via the Rump–Oishi enclosure (MMul4 from
# BallArithmetic.jl), running entirely on the GPU through GemmKernels'
# directed-rounding FPU kernels.
#
# Given A, B ∈ Float64ⁿˣⁿ, we compute the floating-point GEMM twice — once
# rounded toward +∞ and once toward −∞ — to bracket the true product
# elementwise. Midpoint mC = (C1+C2)/2 and radius rC = mC - C1 then enclose
# A*B in the matrix ball BallMatrix(mC, rC).
#
# Requires a CUDA.jl version that exposes the PTX directed-rounding scalar
# intrinsics (CUDA.fma_rm / fma_rp / fma_rn / fma_rz).

function rounded_gemm!(D::CuMatrix{T}, A::CuMatrix{T}, B::CuMatrix{T},
                       R::RoundingMode) where {T<:Union{Float32,Float64}}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(D) == (M, N)

    block_shape = (M = 64, N = 64, K = 32)
    @assert M % block_shape.M == 0
    @assert N % block_shape.N == 0
    @assert K % block_shape.K == 0

    conf = GemmKernels.get_config(;
        gemm_shape = (; M, N, K), block_shape,
        operator = Operator.FPUOpRounded{8, 16, 2, 4, 8, 1, T, T, R},

        global_a_layout = Layout.UnsafeAlignedColMajor{T},
        global_b_layout = Layout.UnsafeAlignedColMajor{T},
        global_c_layout = Layout.Zero{T},
        global_d_layout = Layout.UnsafeAlignedColMajor{T},

        # FPU has no load_c for Layout.Zero — keep shared C/D as concrete layouts.
        shared_c_layout = Layout.UnsafeAlignedColMajor{T},
        shared_d_layout = Layout.UnsafeAlignedColMajor{T},

        is_a_col_major = true,
        is_b_col_major = true,
    )
    GemmKernels.matmul(conf, A, B, D, D; kernel = Kernel.matmul_pipelined)
    return D
end

# MMul4 for AbstractMatrix × AbstractMatrix (no input radius). Mirrors
# BallArithmetic.MMul4(::AbstractMatrix, ::AbstractMatrix): two rounded GEMMs
# bracket the product, then mid/rad are formed in RoundUp.
function mmul4_gpu(A::CuMatrix{T}, B::CuMatrix{T}) where {T<:Union{Float32,Float64}}
    M = size(A, 1); N = size(B, 2)
    C1 = CuArray{T}(undef, M, N)
    C2 = CuArray{T}(undef, M, N)
    rounded_gemm!(C2, A, B, RoundUp)
    rounded_gemm!(C1, A, B, RoundDown)

    half = T(0.5)
    mC = CUDA.mul_rp.(CUDA.add_rp.(C1, C2), half)
    rC = CUDA.sub_rp.(mC, C1)
    return mC, rC
end

_summary(label, mid, rad) = @printf(
    "%-26s  max|mid|=%.4e  max rad=%.4e  mean rad=%.4e\n",
    label, maximum(abs, mid), maximum(rad), sum(rad)/length(rad))

function main(N::Int = 512)
    T = Float64
    A_cpu = rand(T, N, N)
    B_cpu = rand(T, N, N)
    A_gpu = CuArray(A_cpu)
    B_gpu = CuArray(B_cpu)

    # --- Correctness ---
    mC_gpu = Array(mmul4_gpu(A_gpu, B_gpu)[1])
    rC_gpu = Array(mmul4_gpu(A_gpu, B_gpu)[2])
    @assert all(rC_gpu .>= 0) "negative radius detected on GPU"

    ball_cpu = BallArithmetic.MMul4(A_cpu, B_cpu)
    mC_cpu = mid(ball_cpu)
    rC_cpu = rad(ball_cpu)

    println("== Enclosure summary (N = $N, Float64) ==")
    _summary("GPU (GemmKernels):", mC_gpu, rC_gpu)
    _summary("CPU (BallArithmetic):", mC_cpu, rC_cpu)

    @printf "\nmax |Δ mid|        = %.4e\n" maximum(abs.(mC_cpu .- mC_gpu))
    @printf "max |Δ rad|        = %.4e\n" maximum(abs.(rC_cpu .- rC_gpu))
    @printf "mean rad GPU/CPU   = %.3f\n" sum(rC_gpu) / sum(rC_cpu)

    gpu_lo = mC_gpu .- rC_gpu;  gpu_hi = mC_gpu .+ rC_gpu
    cpu_lo = mC_cpu .- rC_cpu;  cpu_hi = mC_cpu .+ rC_cpu
    overlap = all((gpu_lo .<= cpu_hi) .& (cpu_lo .<= gpu_hi))
    println("enclosures overlap = ", overlap)

    # --- Timing ---
    println("\n== Timing (N = $N, Float64) ==")
    t_gpu = @belapsed begin
        mmul4_gpu($A_gpu, $B_gpu); CUDA.synchronize()
    end
    t_cpu = @belapsed BallArithmetic.MMul4($A_cpu, $B_cpu)
    @printf "GPU mmul4_gpu       %8.3f ms\n" t_gpu * 1e3
    @printf "CPU BallArithmetic  %8.3f ms\n" t_cpu * 1e3
    @printf "speedup CPU/GPU     %8.2fx\n" t_cpu / t_gpu

    return nothing
end

isinteractive() || main()
