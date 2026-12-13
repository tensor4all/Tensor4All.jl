"""
    MPO(tt)

ITensorMPS-style wrapper over a `TensorNetworks.TensorTrain` whose tensors each
have exactly two site indices.
"""
mutable struct MPO
    tt::TensorTrain
    function MPO(tt::TensorTrain)
        _validate_chain_topology(tt, "MPO")
        groups = TensorNetworks.siteinds(tt)
        for (position, group) in pairs(groups)
            length(group) == 2 || throw(ArgumentError(
                "MPO expects exactly two site indices at tensor $position, got $(length(group))",
            ))
        end
        return new(tt)
    end
    """
        MPO(tensors::Vector{Tensor})

    Construct an MPO from an existing vector of `Tensor4all.Tensor` objects.
    Each tensor must have at least three indices (two site indices and at least
    one link index). Compatible with the ITensorMPS `MPO(::Vector{ITensor})`
    constructor.
    """
    function MPO(tensors::Vector{<:Tensor})
        isempty(tensors) && throw(ArgumentError("MPO tensor vector must not be empty"))
        return MPO(TensorTrain(tensors))
    end
end

Base.length(W::MPO) = length(W.tt)
Base.keys(W::MPO) = Base.OneTo(length(W))
Base.firstindex(W::MPO) = firstindex(keys(W))
Base.lastindex(W::MPO) = lastindex(keys(W))
Base.axes(W::MPO) = (keys(W),)
Base.axes(W::MPO, d::Integer) = d == 1 ? keys(W) : Base.OneTo(1)
Base.eachindex(W::MPO) = keys(W)
function Base.iterate(W::MPO, state::Int=firstindex(W))
    state > lastindex(W) && return nothing
    return (W[state], state + 1)
end
Base.pairs(W::MPO) = (i => W[i] for i in eachindex(W))
Base.getindex(W::MPO, i::Int) = W.tt[i]
Base.getindex(W::MPO, indices::AbstractVector{<:Integer}) = [W[Int(i)] for i in indices]
Base.getindex(W::MPO, ::Colon) = [W[i] for i in eachindex(W)]
Base.setindex!(W::MPO, tensor::Tensor, i::Int) = setindex!(W.tt, tensor, i)
Base.eltype(W::MPO) = eltype(first(W.tt))
Base.IteratorEltype(::Type{MPO}) = Base.EltypeUnknown()

siteinds(W::MPO) = TensorNetworks.siteinds(W.tt)
function siteind(W::MPO, i::Integer; plev::Union{Nothing,Integer}=nothing)
    group = siteinds(W)[i]
    if plev === nothing
        length(group) == 1 && return only(group)
        throw(ArgumentError(
            "MPO site $i has $(length(group)) site indices; pass plev=... or use siteinds(W)[$i].",
        ))
    end
    matches = filter(index -> index.plev == Int(plev), group)
    length(matches) == 1 || throw(ArgumentError(
        "MPO site $i has $(length(matches)) site indices with plev=$plev; expected exactly one.",
    ))
    return only(matches)
end
siteind(W::MPO, i::Integer, plev::Integer) = siteind(W, i; plev)
linkinds(W::MPO) = TensorNetworks.linkinds(W.tt)
linkind(W::MPO, i::Integer) = TensorNetworks.linkind(W.tt, i)
linkdims(W::MPO) = TensorNetworks.linkdims(W.tt)
rank(W::MPO) = maximum(linkdims(W); init=0)

"""
    to_dense(W::MPO) -> Tensor

Materialize `W` to a dense `Tensor` using the Tensor4all TreeTN backend.
Non-chain MPO topologies are rejected by the `MPO` constructor.
"""
to_dense(W::MPO) = TensorNetworks.to_dense(W.tt)
norm(W::MPO) = TensorNetworks.norm(W.tt)
dag(W::MPO) = MPO(TensorNetworks.dag(W.tt))

"""
    add(A::MPO, B::MPO; cutoff=0.0, maxdim=0) -> MPO
    A + B
    A - B

Add or subtract two MPOs with ITensor-style `cutoff`/`maxdim` keywords. When
backend addition produces a TensorTrain that cannot be represented by the
strict chain `MPO` wrapper, this throws.
"""
function add(a::MPO, b::MPO; cutoff::Real=0.0, maxdim::Integer=0, kwargs...)
    resolved = _compat_truncation_kwargs(; cutoff, maxdim, kwargs...)
    return MPO(TensorNetworks.add(a.tt, b.tt; resolved...))
end

Base.:+(a::MPO, b::MPO) = add(a, b)
Base.:-(w::MPO) = (-1) * w
Base.:-(a::MPO, b::MPO) = add(a, -b)
Base.:*(alpha::Number, w::MPO) = MPO(alpha * w.tt)
Base.:*(w::MPO, alpha::Number) = alpha * w
Base.:/(w::MPO, alpha::Number) = MPO(w.tt / alpha)

function _raw_mpo_blocks(blocks::AbstractVector{<:Array{T,4}}) where {T}
    isempty(blocks) && throw(ArgumentError("MPO raw block constructor requires at least one block"))
    return [copy(block) for block in blocks]
end

"""
    MPO(blocks, input_sites, output_sites)

Construct an MPO wrapper from raw blocks in `(left_link, input_site,
output_site, right_link)` order.
"""
function MPO(
    blocks::AbstractVector{<:Array{T,4}},
    input_sites::AbstractVector{<:Index},
    output_sites::AbstractVector{<:Index},
) where {T}
    stt = SimpleTT.TensorTrain{T,4}(_raw_mpo_blocks(blocks))
    return MPO(TensorNetworks.TensorTrain(stt, input_sites, output_sites))
end

"""
    maxlinkdim(m::MPS) -> Int
    maxlinkdim(w::MPO) -> Int

Return the maximum bond dimension (link index dimension) of `m` or `w`.
Equivalent to `rank(m)` / `rank(w)`. Compatible with `ITensorMPS.maxlinkdim`.
"""
maxlinkdim(m::MPS) = rank(m)
maxlinkdim(w::MPO) = rank(w)

"""
    data(m::MPS) -> Vector{Tensor}
    data(w::MPO) -> Vector{Tensor}
    data(tt::TensorTrain) -> Vector{Tensor}

Return the underlying tensor storage vector. Compatible with `ITensors.data`.
"""
data(m::MPS) = m.tt.data
data(w::MPO) = w.tt.data
data(tt::TensorTrain) = tt.data

Base.getproperty(m::MPS, name::Symbol) =
    name === :data ? data(m) : getfield(m, name)
Base.getproperty(w::MPO, name::Symbol) =
    name === :data ? data(w) : getfield(w, name)

Base.propertynames(::MPS, private::Bool=false) =
    private ? (:tt, :data) : (:data,)
Base.propertynames(::MPO, private::Bool=false) =
    private ? (:tt, :data) : (:data,)

function _tensor_vector(value)
    return Tensor[tensor for tensor in value]
end

function Base.setproperty!(m::MPS, name::Symbol, value)
    if name === :data
        tt = TensorTrain(_tensor_vector(value))
        MPS(tt) # validate MPS site structure before mutating `m`
        setfield!(m, :tt, tt)
        return value
    end
    return setfield!(m, name, value)
end

function Base.setproperty!(w::MPO, name::Symbol, value)
    if name === :data
        tt = TensorTrain(_tensor_vector(value))
        MPO(tt) # validate MPO site structure before mutating `w`
        setfield!(w, :tt, tt)
        return value
    end
    return setfield!(w, name, value)
end
