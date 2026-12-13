"""
    random_itensor([rng], [T=Float64], inds...) -> Tensor

Create a random dense `Tensor` over `inds`, filled with Gaussian entries.
This mirrors the common `ITensors.random_itensor` helper used in tests and
examples. Pass an `AbstractRNG` and/or element type explicitly for
deterministic or complex-valued tensors.
"""
random_itensor(indices::Index...) =
    random_itensor(Random.default_rng(), Float64, indices...)
random_itensor(indices::AbstractVector{<:Index}) =
    random_itensor(Random.default_rng(), Float64, indices...)
random_itensor(T::Type{<:Number}, indices::Index...) =
    random_itensor(Random.default_rng(), T, indices...)
random_itensor(T::Type{<:Number}, indices::AbstractVector{<:Index}) =
    random_itensor(Random.default_rng(), T, indices...)
random_itensor(rng::Random.AbstractRNG, indices::Index...) =
    random_itensor(rng, Float64, indices...)
random_itensor(rng::Random.AbstractRNG, indices::AbstractVector{<:Index}) =
    random_itensor(rng, Float64, indices...)

function random_itensor(rng::Random.AbstractRNG, T::Type{<:Number}, indices::Index...)
    return Tensor(randn(rng, T, dim.(indices)...), indices...)
end

function random_itensor(rng::Random.AbstractRNG, T::Type{<:Number}, indices::AbstractVector{<:Index})
    return random_itensor(rng, T, indices...)
end

"""
    random_mps(sites; linkdims=1)
    random_mps(T, sites; linkdims=1)
    random_mps(rng, T, sites; linkdims=1)

Construct a normalized random `MPS` over `sites` using Tensor4all's
`TensorNetworks.random_tt` implementation. The call patterns mirror
`ITensorMPS.random_mps` for migration-oriented tests and examples.
"""
random_mps(sites::AbstractVector{<:Index}; linkdims=1) =
    MPS(TensorNetworks.random_tt(collect(sites); linkdims))
random_mps(T::Type{<:Number}, sites::AbstractVector{<:Index}; linkdims=1) =
    MPS(TensorNetworks.random_tt(T, collect(sites); linkdims))
random_mps(rng::Random.AbstractRNG, sites::AbstractVector{<:Index}; linkdims=1) =
    MPS(TensorNetworks.random_tt(rng, collect(sites); linkdims))
random_mps(rng::Random.AbstractRNG, T::Type{<:Number}, sites::AbstractVector{<:Index}; linkdims=1) =
    MPS(TensorNetworks.random_tt(rng, T, collect(sites); linkdims))

function _compat_method(method, alg)
    alg === nothing || return Symbol(alg)
    method === nothing && return :zipup
    return Symbol(method)
end

function _compat_backend_kwargs(;
    cutoff::Real=0.0,
    threshold::Real=cutoff,
    alg=nothing,
    method=nothing,
    kwargs...,
)
    return (; method=_compat_method(method, alg), threshold=threshold, kwargs...)
end

function _mpo_input_output_sites(W::MPO)
    groups = siteinds(W)
    all(group -> length(group) == 2, groups) || throw(ArgumentError(
        "ITensorCompat.apply expects each MPO tensor to have exactly two site indices.",
    ))
    input = [group[1] for group in groups]
    output = [group[2] for group in groups]
    return input, output
end

"""
    apply(W::MPO, m::MPS; cutoff=0.0, alg=nothing, method=nothing, kwargs...) -> MPS

Apply MPO `W` to MPS `m` and return an `MPS`. The fast path uses
`TensorNetworks.apply` with `W` represented as a chain-compatible
`LinearOperator`. `cutoff` is translated to Tensor4all's `threshold`; `alg`
accepts ITensor-style strings/symbols such as `"naive"` and is translated to
Tensor4all's `method` keyword.
"""
function apply(W::MPO, m::MPS; cutoff::Real=0.0, alg=nothing, method=nothing, kwargs...)
    input, output = _mpo_input_output_sites(W)
    length(input) == length(m) || throw(DimensionMismatch(
        "MPO has $(length(input)) sites but MPS has $(length(m)) sites",
    ))
    resolved = _compat_backend_kwargs(; cutoff, alg, method, kwargs...)
    op = TensorNetworks.LinearOperator(; mpo=W.tt, input_indices=input, output_indices=output)
    TensorNetworks.set_iospaces!(op, siteinds(m), output)
    return MPS(TensorNetworks.apply(op, m.tt; resolved...))
end

"""
    apply(A::MPO, B::MPO; cutoff=0.0, alg=nothing, method=nothing, kwargs...) -> MPO

Compose two MPOs by contracting their shared site indices. This is a thin
ITensorCompat wrapper over `TensorNetworks.contract`; `cutoff` and `alg` are
mapped as in `apply(MPO, MPS)`.
"""
function apply(A::MPO, B::MPO; cutoff::Real=0.0, alg=nothing, method=nothing, kwargs...)
    resolved = _compat_backend_kwargs(; cutoff, alg, method, kwargs...)
    return MPO(TensorNetworks.contract(A.tt, B.tt; resolved...))
end

"""
    prime(m::MPS, n::Integer=1) -> MPS
    prime(w::MPO, n::Integer=1) -> MPO

Return a copy of `m`/`w` with site index prime levels increased by `n`.
Tensor data is shared (not copied). Compatible with `ITensorMPS.prime`.
"""
function prime(m::MPS, n::Integer=1)
    sites = siteinds(m)
    primed = prime.(sites, Ref(n))
    tt = replace_siteinds_shared(m.tt, sites, primed)
    return MPS(tt)
end

function prime(w::MPO, n::Integer=1)
    groups = TensorNetworks.siteinds(w.tt)
    flat_old = reduce(vcat, groups)
    flat_new = [prime(idx, n) for idx in flat_old]
    tt = replace_siteinds_shared(w.tt, flat_old, flat_new)
    return MPO(tt)
end

"""
    prime!(m::MPS, n::Integer=1) -> MPS
    prime!(w::MPO, n::Integer=1) -> MPO

In-place version of [`prime`](@ref). Modifies site index prime levels in place
and returns the mutated MPS/MPO. Compatible with `ITensorMPS.prime!`.
"""
function prime!(m::MPS, n::Integer=1)
    sites = siteinds(m)
    primed = prime.(sites, Ref(n))
    TensorNetworks.replace_siteinds!(m.tt, sites, primed)
    return m
end

function prime!(w::MPO, n::Integer=1)
    groups = TensorNetworks.siteinds(w.tt)
    flat_old = reduce(vcat, groups)
    flat_new = [prime(idx, n) for idx in flat_old]
    TensorNetworks.replace_siteinds!(w.tt, flat_old, flat_new)
    return w
end

"""
    replaceprime(m::MPS, pairs::Pair{Int,Int}...) -> MPS
    replaceprime(w::MPO, pairs::Pair{Int,Int}...) -> MPO

Replace prime levels in site indices of `m`/`w` according to `pairs`.
Each pair `old => new` replaces indices with `plev == old` to `plev == new`.
Compatible with `ITensorMPS.replaceprime`.
"""
function replaceprime(m::MPS, pairs::Pair{Int,Int}...)
    sites = siteinds(m)
    mapped = map(sites) do idx
        for (old, new) in pairs
            plev(idx) == old && return setprime(idx, new)
        end
        return idx
    end
    tt = replace_siteinds_shared(m.tt, sites, mapped)
    return MPS(tt)
end

function replaceprime(w::MPO, pairs::Pair{Int,Int}...)
    groups = TensorNetworks.siteinds(w.tt)
    mapped = map(groups) do group
        map(group) do idx
            for (old, new) in pairs
                plev(idx) == old && return setprime(idx, new)
            end
            return idx
        end
    end
    flat_old = reduce(vcat, groups)
    flat_new = reduce(vcat, mapped)
    tt = replace_siteinds_shared(w.tt, flat_old, flat_new)
    return MPO(tt)
end

"""
    sim(::typeof(siteinds), m::MPS) -> Vector{Index}
    sim(::typeof(siteinds), w::MPO) -> Vector{Vector{Index}}

Return cloned site indices with fresh IDs but matching dimensions, tags, and
prime levels. Compatible with ITensorMPS's `sim(siteinds, mps)` pattern.
"""
sim(::typeof(siteinds), m::MPS) = [sim(idx) for idx in siteinds(m)]

sim(::typeof(siteinds), w::MPO) = [[sim(idx) for idx in group] for group in TensorNetworks.siteinds(w.tt)]
