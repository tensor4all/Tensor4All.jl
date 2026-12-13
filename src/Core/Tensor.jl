"""
    Tensor(data, inds; backend_handle=nothing)

Create a tensor from dense array data and index metadata.

This constructor validates metadata and shape consistency, then immediately
creates a backend tensor handle. `Tensor` stores the handle and Julia-side
index metadata only; use [`copy_data`](@ref) or `Array(t, inds...)` to
explicitly materialize a fresh dense Julia copy.

# Examples
```jldoctest
julia> using Tensor4all

julia> i = Index(2; tags=["i"]);

julia> j = Index(3; tags=["j"]);

julia> t = Tensor(reshape(collect(1.0:6.0), 2, 3), [i, j]);

julia> (rank(t), dims(t))
(2, (2, 3))
```
"""
mutable struct Tensor{T,N}
    handle::TensorHandle
    inds::Vector{Index}
end

"""
    ITensor

Compatibility alias for [`Tensor`](@ref). Constructor calls such as
`ITensor(data, i, j)` use Tensor4all's Julia-owned tensor object model.
"""
const ITensor = Tensor

function Tensor(
    data::Array{T,N},
    inds::AbstractVector{Index};
    backend_handle::Union{Nothing,Ptr{Cvoid},TensorHandle}=nothing,
    structured_storage::Union{Nothing,StructuredTensorStorage{T}}=nothing,
) where {T,N}
    length(inds) == N || throw(DimensionMismatch(
        "Tensor rank $N requires $N indices, got $(length(inds))",
    ))
    expected_dims = Tuple(dim.(inds))
    expected_dims == size(data) || throw(DimensionMismatch(
        "Tensor dimensions $expected_dims do not match data size $(size(data))",
    ))
    _validate_structured_storage(structured_storage, expected_dims)
    indices = collect(inds)
    if backend_handle === nothing
        handle = TensorHandle(_core_new_tensor_handle_from_array(data, indices, structured_storage))
        return Tensor{T,N}(handle, indices)
    end
    handle = backend_handle isa TensorHandle ? backend_handle : TensorHandle(backend_handle; owned=false)
    return Tensor{T,N}(handle, indices)
end

function _tensor_from_backend_handle(
    handle::TensorHandle,
    indices::AbstractVector{Index},
    ::Type{T},
    ::Val{N};
    structured_storage::Union{Nothing,StructuredTensorStorage{T}}=nothing,
) where {T,N}
    length(indices) == N || throw(DimensionMismatch(
        "Tensor rank $N requires $N indices, got $(length(indices))",
    ))
    return Tensor{T,N}(handle, collect(indices))
end

function Tensor(
    data::AbstractArray,
    inds::AbstractVector{Index};
    backend_handle=nothing,
    structured_storage=nothing,
)
    throw(ArgumentError(
        "Array must be contiguous in memory for C API. Got $(typeof(data)). Use collect(data) to make a contiguous copy.",
    ))
end

Tensor(data::Array, inds::Index...) = Tensor(data, collect(inds))
Tensor(value::Number) = Tensor(fill(value), Index[])

"""
    Tensor(value, inds...)
    ITensor(value, inds...)

Create a dense tensor filled with scalar `value` over the supplied indices.
This is an ITensors-compatible convenience constructor; `ITensor` is an alias
of `Tensor`, so both spellings share the same implementation.
"""
function Tensor(value::Number, first_index::Index, rest_indices::Index...)
    indices = Index[first_index, rest_indices...]
    return Tensor(fill(value, dim.(indices)...), indices)
end

Base.eltype(::Tensor{T}) where {T} = T

function Base.getproperty(t::Tensor, name::Symbol)
    name === :backend_handle && return getfield(t, :handle)
    name === :data && throw(
        ArgumentError("Tensor.data has been removed. Use copy_data(t) or Array(t) to materialize a fresh dense copy."),
    )
    name === :structured_storage && throw(
        ArgumentError("Tensor.structured_storage has been removed. Use structured_storage_info(t) or structured_payload(t)."),
    )
    return getfield(t, name)
end

"""
    inds(t)

Return a copy of the index metadata attached to `t`.
"""
inds(t::Tensor) = copy(t.inds)

"""
    rank(t)

Return the tensor rank of `t`.
"""
rank(t::Tensor) = length(t.inds)

"""
    dims(t)

Return the logical dimensions of `t`.
"""
dims(t::Tensor) = _tensor_dims_from_owned_handle(getfield(t, :handle))

"""
    copy_data(t::Tensor)
    copy_data(t::Tensor, inds::Index...)

Materialize `t` as a fresh dense Julia `Array`. Mutating the returned array
does not mutate `t`. When indices are provided, the copy is returned in the
requested index order.
"""
function copy_data(t::Tensor{T,N}) where {T,N}
    return _copy_data_from_handle(getfield(t, :handle), T, Val(N), dims(t))
end

function copy_data(t::Tensor, requested_inds::Index...)
    isempty(requested_inds) && return copy_data(t)
    perm = _match_index_permutation(inds(t), collect(requested_inds))
    data = copy_data(t)
    return perm == Tuple(1:rank(t)) ? data : permutedims(data, perm)
end

copy_data(t::Tensor, requested_inds::AbstractVector{<:Index}) = copy_data(t, requested_inds...)

Base.Array(t::Tensor, requested_inds::Index...) = copy_data(t, requested_inds...)

function Base.copy(t::Tensor)
    return Tensor(
        copy_data(t),
        inds(t);
        structured_storage=_structured_storage_from_tensor(t),
    )
end

function Base.deepcopy_internal(t::Tensor, stackdict::IdDict)
    haskey(stackdict, t) && return stackdict[t]
    result = Tensor(
        copy_data(t),
        Base.deepcopy_internal(getfield(t, :inds), stackdict);
        structured_storage=_structured_storage_from_tensor(t),
    )
    stackdict[t] = result
    return result
end

commoninds(a::Tensor, b::Tensor) = commoninds(inds(a), inds(b))
uniqueinds(a::Tensor, b::Tensor) = uniqueinds(inds(a), inds(b))

"""
    hasinds(t, inds...)

Return `true` when all queried indices are attached to `t`.
"""
hasinds(t::Tensor, query::Index...) = all(index -> index in t.inds, query)

"""
    scalar(t)

Return the scalar value stored in a rank-0 tensor.
"""
function scalar(t::Tensor)
    rank(t) == 0 || throw(ArgumentError("scalar requires a rank-0 Tensor, got rank $(rank(t))"))
    return only(copy_data(t))
end
