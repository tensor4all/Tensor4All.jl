"""
    ITensorCompat

Opt-in migration facade providing ITensorMPS-style [`MPS`](@ref) and
[`MPO`](@ref) wrappers over [`Tensor4all.TensorNetworks.TensorTrain`](@ref).
"""
module ITensorCompat

import Random
import ..Tensor4all: Index, Tensor, commoninds, dim, rank, inds, scalar, prime, setprime, sim, plev
import ..SimpleTT
import ..TensorNetworks
import ..TensorNetworks: TensorTrain
import ..TensorNetworks: add, apply, dag, dot, evaluate, inner, linkdims, linkind, linkinds, norm, siteinds, to_dense
import ..TensorNetworks: orthogonalize, truncate
import ..TensorNetworks: replace_siteinds, replace_siteinds!, replace_siteinds_shared
import ..TensorNetworks: SvdTruncationPolicy

export MPS, MPO
export siteind, siteinds, linkind, linkinds, linkdims, rank
export add, apply, dag, dot, evaluate, inner, norm, replace_siteinds, replace_siteinds!, to_dense
export fixinds, suminds, projectinds, scalar
export maxlinkdim, data
export prime, prime!, replaceprime
export orthogonalize!, truncate!
export random_itensor, random_mps

const ITENSORS_CUTOFF_POLICY = SvdTruncationPolicy(
    measure=:squared_value,
    rule=:discarded_tail_sum,
)

include("mps.jl")
include("mpo.jl")
include("operations.jl")

end
