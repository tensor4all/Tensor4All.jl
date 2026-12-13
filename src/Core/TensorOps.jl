import Base: +, -, *, /
import LinearAlgebra: norm

# Broadcasting over a rank-0 tensor data yields a bare scalar instead of a 0-dimensional
# array, so the arithmetic below normalises the result back. Without this,
# `2 * Tensor(3.0)` would try to build `Tensor(6.0, Index[])`, which has no constructor.
_dense_broadcast(x::AbstractArray) = x
_dense_broadcast(x::Number) = fill(x)

"""
    prime(t, n=1)

Return `t` with all attached indices primed by `n`.
"""
function prime(t::Tensor, n::Integer=1)
    return Tensor(
        copy_data(t),
        prime.(inds(t), Ref(n));
        structured_storage=_structured_storage_from_tensor(t),
    )
end

"""
    dag(t)

Return the elementwise complex-conjugated tensor with the same index metadata.
"""
dag(t::Tensor) = Tensor(
    conj(copy_data(t)),
    inds(t);
    structured_storage=_map_structured_payload(conj, _structured_storage_from_tensor(t)),
)

"""
    swapinds(t, a, b)

Swap index metadata `a` and `b` on `t`.
"""
function swapinds(t::Tensor, a::Index, b::Index)
    swapped = map(inds(t)) do idx
        idx == a ? b : idx == b ? a : idx
    end
    return Tensor(
        copy_data(t),
        swapped;
        structured_storage=_structured_storage_from_tensor(t),
    )
end

"""
    replaceind(t, old, new)

Return a copy of `t` with index metadata `old` replaced by `new`.
"""
function replaceind(t::Tensor, old::Index, new::Index)
    return Tensor(
        copy_data(t),
        replaceind(inds(t), old, new);
        structured_storage=_structured_storage_from_tensor(t),
    )
end

replaceind(t::Tensor, replacement::Pair{Index,Index}) = replaceind(
    t,
    first(replacement),
    last(replacement),
)

"""
    replaceinds(t, replacements...)

Return a copy of `t` with multiple index metadata replacements applied.
"""
function replaceinds(t::Tensor, replacements::Pair{Index,Index}...)
    return Tensor(
        copy_data(t),
        replaceinds(inds(t), replacements...);
        structured_storage=_structured_storage_from_tensor(t),
    )
end

function replaceinds(
    t::Tensor,
    oldinds::AbstractVector{Index},
    newinds::AbstractVector{Index},
)
    return Tensor(
        copy_data(t),
        replaceinds(inds(t), oldinds, newinds);
        structured_storage=_structured_storage_from_tensor(t),
    )
end

function replaceinds(
    t::Tensor,
    oldinds::Tuple{Vararg{Index}},
    newinds::Tuple{Vararg{Index}},
)
    return Tensor(
        copy_data(t),
        replaceinds(inds(t), oldinds, newinds);
        structured_storage=_structured_storage_from_tensor(t),
    )
end

"""
    replaceind!(t, old, new)

Replace index metadata `old` by `new` in `t`.
"""
function replaceind!(t::Tensor, old::Index, new::Index)
    _replace_tensor_indices_and_rebuild_handle!(t, replaceind(t.inds, old, new))
    return t
end

replaceind!(t::Tensor, replacement::Pair{Index,Index}) = replaceind!(
    t,
    first(replacement),
    last(replacement),
)

"""
    replaceinds!(t, replacements...)

Apply multiple index metadata replacements in place to `t`.
"""
function replaceinds!(t::Tensor, replacements::Pair{Index,Index}...)
    _replace_tensor_indices_and_rebuild_handle!(t, replaceinds(t.inds, replacements...))
    return t
end

function replaceinds!(
    t::Tensor,
    oldinds::AbstractVector{Index},
    newinds::AbstractVector{Index},
)
    _replace_tensor_indices_and_rebuild_handle!(t, replaceinds(t.inds, oldinds, newinds))
    return t
end

function replaceinds!(
    t::Tensor,
    oldinds::Tuple{Vararg{Index}},
    newinds::Tuple{Vararg{Index}},
)
    _replace_tensor_indices_and_rebuild_handle!(t, replaceinds(t.inds, oldinds, newinds))
    return t
end

function _replace_tensor_indices_and_rebuild_handle!(t::Tensor{T,N}, newinds::AbstractVector{Index}) where {T,N}
    data = copy_data(t)
    storage = _structured_storage_from_tensor(t)
    _validate_structured_storage(storage, size(data))
    handle = TensorHandle(_core_new_tensor_handle_from_array(data, collect(newinds), storage))
    t.inds .= newinds
    t.handle = handle
    return t
end

"""
    _match_index_permutation(source_inds, target_inds)

Return the permutation that reorders `source_inds` to match `target_inds`.
Throws `ArgumentError` if the index sets do not match.
"""
function _match_index_permutation(source_inds::Vector{Index}, target_inds::Vector{Index})
    length(source_inds) == length(target_inds) || throw(
        DimensionMismatch("Tensor ranks differ: $(length(source_inds)) vs $(length(target_inds))"),
    )

    perm = Int[]
    for target_idx in target_inds
        pos = findfirst(==(target_idx), source_inds)
        pos === nothing && throw(ArgumentError(
            "Index $target_idx not found in source indices $source_inds",
        ))
        push!(perm, pos)
    end

    length(Set(perm)) == length(perm) || throw(ArgumentError(
        "Duplicate index match: source=$source_inds target=$target_inds",
    ))
    return Tuple(perm)
end

function _permute_to_match(a::Tensor, b::Tensor)
    perm = _match_index_permutation(inds(b), inds(a))
    data = copy_data(b)
    return perm == Tuple(1:rank(a)) ? data : permutedims(data, perm)
end

function Base.:+(a::Tensor, b::Tensor)
    b_data = _permute_to_match(a, b)
    return Tensor(_dense_broadcast(copy_data(a) .+ b_data), inds(a))
end

function Base.:-(a::Tensor, b::Tensor)
    b_data = _permute_to_match(a, b)
    return Tensor(_dense_broadcast(copy_data(a) .- b_data), inds(a))
end

Base.:-(t::Tensor) = Tensor(
    -copy_data(t),
    inds(t);
    structured_storage=_map_structured_payload(-, _structured_storage_from_tensor(t)),
)

function Base.:*(α::Number, t::Tensor)
    return Tensor(
        _dense_broadcast(α .* copy_data(t)),
        inds(t);
        structured_storage=_map_structured_payload(x -> α * x, _structured_storage_from_tensor(t)),
    )
end

Base.:*(t::Tensor, α::Number) = α * t
Base.:*(a::Tensor, b::Tensor) = contract(a, b)

function Base.:/(t::Tensor, α::Number)
    return Tensor(
        _dense_broadcast(copy_data(t) ./ α),
        inds(t);
        structured_storage=_map_structured_payload(x -> x / α, _structured_storage_from_tensor(t)),
    )
end

norm(t::Tensor) = norm(copy_data(t))

function Base.isapprox(
    a::Tensor,
    b::Tensor;
    atol::Real=0,
    rtol::Real=Base.rtoldefault(eltype(a), eltype(b), atol),
)
    b_data = _permute_to_match(a, b)
    return isapprox(copy_data(a), b_data; atol=atol, rtol=rtol)
end
