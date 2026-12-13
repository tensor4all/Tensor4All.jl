function _validate_chain_topology(tt::TensorTrain, label::AbstractString)
    length(tt) <= 1 && return nothing
    for position in eachindex(tt.data)
        length(Set(inds(tt[position]))) == length(inds(tt[position])) || throw(ArgumentError(
            "$label tensor $position contains duplicate indices",
        ))
    end
    for i in 1:(length(tt) - 1)
        shared = commoninds(inds(tt[i]), inds(tt[i + 1]))
        length(shared) == 1 || throw(ArgumentError(
            "$label expects exactly 1 shared link index between sites $i and $(i + 1), got $(length(shared))",
        ))
    end
    for i in 1:length(tt), j in (i + 2):length(tt)
        shared = commoninds(inds(tt[i]), inds(tt[j]))
        isempty(shared) || throw(ArgumentError(
            "$label expects a chain topology, but sites $i and $j share non-adjacent index/indices $shared",
        ))
    end
    return nothing
end

"""
    MPS(tt)

ITensorMPS-style wrapper over a `TensorNetworks.TensorTrain` whose tensors each
have exactly one site index. The wrapped `TensorTrain` remains the storage and
execution boundary.
"""
mutable struct MPS
    tt::TensorTrain
    function MPS(tt::TensorTrain)
        _is_scalar_mps_train(tt) && return new(tt)
        _validate_chain_topology(tt, "MPS")
        groups = TensorNetworks.siteinds(tt)
        for (position, group) in pairs(groups)
            length(group) == 1 || throw(ArgumentError(
                "MPS expects exactly one site index at tensor $position, got $(length(group))",
            ))
        end
        return new(tt)
    end
end

_is_scalar_mps_train(tt::TensorTrain) =
    length(tt.data) == 1 && rank(only(tt.data)) == 0

Base.length(m::MPS) = _is_scalar_mps_train(m.tt) ? 0 : length(m.tt)
Base.keys(m::MPS) = Base.OneTo(length(m))
Base.firstindex(m::MPS) = firstindex(keys(m))
Base.lastindex(m::MPS) = lastindex(keys(m))
Base.axes(m::MPS) = (keys(m),)
Base.axes(m::MPS, d::Integer) = d == 1 ? keys(m) : Base.OneTo(1)
Base.eachindex(m::MPS) = keys(m)
function Base.iterate(m::MPS, state::Int=firstindex(m))
    state > lastindex(m) && return nothing
    return (m[state], state + 1)
end
Base.pairs(m::MPS) = (i => m[i] for i in eachindex(m))
Base.getindex(m::MPS, i::Int) = m.tt[i]
Base.getindex(m::MPS, indices::AbstractVector{<:Integer}) = [m[Int(i)] for i in indices]
Base.getindex(m::MPS, ::Colon) = [m[i] for i in eachindex(m)]
Base.setindex!(m::MPS, tensor::Tensor, i::Int) = setindex!(m.tt, tensor, i)
Base.eltype(m::MPS) = eltype(first(m.tt))
Base.IteratorEltype(::Type{MPS}) = Base.EltypeUnknown()

siteinds(m::MPS) = _is_scalar_mps_train(m.tt) ? Index[] : [only(group) for group in TensorNetworks.siteinds(m.tt)]

"""
    siteind(m::MPS, i) -> Index
    siteind(W::MPO, i; plev=nothing) -> Index

Return a single site index at position `i`. For an `MPS`, this is
`siteinds(m)[i]`. For an `MPO`, pass `plev=` when the tensor has both input
and output site indices; omitting `plev` is only accepted when there is exactly
one site index.
"""
siteind(m::MPS, i::Integer) = siteinds(m)[i]
linkinds(m::MPS) = TensorNetworks.linkinds(m.tt)
linkind(m::MPS, i::Integer) = TensorNetworks.linkind(m.tt, i)
linkdims(m::MPS) = TensorNetworks.linkdims(m.tt)
rank(m::MPS) = maximum(linkdims(m); init=0)

"""
    siteinds(dim, n; tags="Site") -> Vector{Index}

Construct `n` site indices with dimension `dim`. The generated tags are
`tags` and `"n=i"`, matching Tensor4all's MPS constructor convention while
covering the common ITensor-style `siteinds(dim, n)` test/helper pattern.
"""
function siteinds(dim::Integer, n::Integer; tags::Union{AbstractString,AbstractVector{<:AbstractString}}="Site")
    n >= 0 || throw(ArgumentError("number of site indices must be nonnegative, got $n"))
    base_tags = tags isa AbstractString ? [String(tags)] : String.(tags)
    return [Index(dim; tags=[base_tags..., "n=$i"]) for i in 1:Int(n)]
end

function _mps_links(blocks::AbstractVector{<:Array{T,3}}) where {T}
    return [Index(size(blocks[i], 3); tags=["Link", "l=$i"]) for i in 1:(length(blocks) - 1)]
end

function _validate_mps_blocks(blocks::AbstractVector{<:Array{T,3}}, sites::AbstractVector{<:Index}) where {T}
    length(blocks) == length(sites) || throw(DimensionMismatch(
        "Need one MPS block per site, got $(length(blocks)) blocks and $(length(sites)) sites",
    ))
    isempty(blocks) && throw(ArgumentError("MPS blocks must not be empty"))

    size(first(blocks), 1) == 1 || throw(DimensionMismatch(
        "First MPS block must have left boundary dimension 1, got $(size(first(blocks), 1))",
    ))
    size(last(blocks), 3) == 1 || throw(DimensionMismatch(
        "Last MPS block must have right boundary dimension 1, got $(size(last(blocks), 3))",
    ))

    for i in eachindex(blocks)
        size(blocks[i], 2) == dim(sites[i]) || throw(DimensionMismatch(
            "Block $i physical dimension $(size(blocks[i], 2)) does not match site dimension $(dim(sites[i]))",
        ))
    end
    for i in 1:(length(blocks) - 1)
        size(blocks[i], 3) == size(blocks[i + 1], 1) || throw(DimensionMismatch(
            "MPS bond $i has mismatched dimensions $(size(blocks[i], 3)) and $(size(blocks[i + 1], 1))",
        ))
    end
    return nothing
end

function MPS(blocks::AbstractVector{<:Array{T,3}}, sites::AbstractVector{<:Index}) where {T}
    _validate_mps_blocks(blocks, sites)
    links = _mps_links(blocks)
    tensors = Tensor[]
    for i in eachindex(blocks)
        if length(blocks) == 1
            push!(tensors, Tensor(collect(dropdims(blocks[i]; dims=(1, 3))), [sites[i]]))
        elseif i == 1
            push!(tensors, Tensor(collect(dropdims(blocks[i]; dims=1)), [sites[i], links[i]]))
        elseif i == length(blocks)
            push!(tensors, Tensor(collect(dropdims(blocks[i]; dims=3)), [links[i - 1], sites[i]]))
        else
            push!(tensors, Tensor(blocks[i], [links[i - 1], sites[i], links[i]]))
        end
    end
    return MPS(TensorTrain(tensors))
end

function MPS(blocks::AbstractVector{<:Array{T,3}}) where {T}
    sites = [Index(size(blocks[i], 2); tags=["Site", "n=$i"]) for i in eachindex(blocks)]
    return MPS(blocks, sites)
end

dot(a::MPS, b::MPS) = TensorNetworks.dot(a.tt, b.tt)
inner(a::MPS, b::MPS) = TensorNetworks.inner(a.tt, b.tt)
norm(m::MPS) = TensorNetworks.norm(m.tt)
to_dense(m::MPS) = _is_scalar_mps_train(m.tt) ? only(m.tt.data) : TensorNetworks.to_dense(m.tt)

function evaluate(m::MPS, args...)
    if _is_scalar_mps_train(m.tt)
        isempty(args) || throw(ArgumentError("scalar MPS evaluate does not accept indices or values"))
        return scalar(m)
    end
    return TensorNetworks.evaluate(m.tt, args...)
end

function scalar(m::MPS)
    _is_scalar_mps_train(m.tt) && return scalar(only(m.tt.data))
    return scalar(to_dense(m))
end

function _maybe_wrap_mps(tt::TensorTrain)
    try
        return MPS(tt)
    catch err
        err isa ArgumentError || rethrow()
        return tt
    end
end

function _compat_truncation_kwargs(; cutoff::Real=0.0, maxdim::Integer=0, require_control::Bool=false, kwargs...)
    native_keys = (:threshold, :svd_policy)
    used_native = [key for key in keys(kwargs) if key in native_keys]
    isempty(used_native) || throw(ArgumentError(
        "ITensorCompat truncation is cutoff-only; got native Tensor4all keyword(s) $(Tuple(used_native)). Use TensorNetworks.truncate for threshold or svd_policy.",
    ))
    cutoff >= 0 || throw(ArgumentError("cutoff must be nonnegative, got $cutoff"))
    maxdim >= 0 || throw(ArgumentError("maxdim must be nonnegative, got $maxdim"))
    isempty(kwargs) || throw(ArgumentError(
        "Unknown ITensorCompat truncation keyword(s) $(Tuple(keys(kwargs)))",
    ))
    (!require_control || cutoff > 0 || maxdim > 0) || throw(ArgumentError(
        "At least one of cutoff or maxdim must be specified",
    ))
    return (; threshold=cutoff, maxdim=maxdim, svd_policy=ITENSORS_CUTOFF_POLICY)
end

function add(a::MPS, b::MPS; cutoff::Real=0.0, maxdim::Integer=0, kwargs...)
    resolved = _compat_truncation_kwargs(; cutoff, maxdim, kwargs...)
    return MPS(TensorNetworks.add(a.tt, b.tt; resolved...))
end

Base.:+(a::MPS, b::MPS) = add(a, b)
Base.:-(m::MPS) = (-1) * m
Base.:-(a::MPS, b::MPS) = add(a, -b)
Base.:*(alpha::Number, m::MPS) = MPS(alpha * m.tt)
Base.:*(m::MPS, alpha::Number) = alpha * m
Base.:/(m::MPS, alpha::Number) = MPS(m.tt / alpha)
dag(m::MPS) = MPS(TensorNetworks.dag(m.tt))

function replace_siteinds(m::MPS, oldsites, newsites)
    return MPS(TensorNetworks.replace_siteinds(m.tt, collect(oldsites), collect(newsites)))
end

function replace_siteinds!(m::MPS, oldsites, newsites)
    TensorNetworks.replace_siteinds!(m.tt, collect(oldsites), collect(newsites))
    return m
end

fixinds(m::MPS, replacements::Pair{Index,<:Integer}...) =
    _maybe_wrap_mps(TensorNetworks.fixinds(m.tt, replacements...))

suminds(m::MPS, indices::Index...) =
    _maybe_wrap_mps(TensorNetworks.suminds(m.tt, indices...))

projectinds(m::MPS, replacements::Pair{Index,<:AbstractVector{<:Integer}}...) =
    _maybe_wrap_mps(TensorNetworks.projectinds(m.tt, replacements...))

"""
    orthogonalize!(m, site; kwargs...)

Canonicalize `m` at `site`, replacing the wrapped `TensorTrain` and returning
`m`.
"""
function orthogonalize!(m::MPS, site::Integer; kwargs...)
    m.tt = TensorNetworks.orthogonalize(m.tt, site; kwargs...)
    return m
end

"""
    truncate!(m; cutoff=0.0, maxdim=0, kwargs...)

Truncate `m` with ITensors-style `cutoff` semantics. Tensor4all-native
`threshold` and `svd_policy` keywords are intentionally rejected in this
compatibility facade.
"""
function truncate!(m::MPS; cutoff::Real=0.0, maxdim::Integer=0, kwargs...)
    resolved = _compat_truncation_kwargs(; cutoff, maxdim, require_control=true, kwargs...)
    _is_scalar_mps_train(m.tt) && return m
    m.tt = TensorNetworks.truncate(m.tt; resolved...)
    return m
end
