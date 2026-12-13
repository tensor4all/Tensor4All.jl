function _validate_structured_storage(
    storage::Union{Nothing,StructuredTensorStorage},
    logical_dims::Tuple,
)
    storage === nothing && return nothing
    storage.kind in (:diagonal, :structured) || throw(
        ArgumentError("structured storage kind must be :diagonal or :structured, got $(storage.kind)"),
    )
    all(>(0), storage.payload_dims) || throw(
        ArgumentError("payload dimensions must be positive, got $(storage.payload_dims)"),
    )
    length(storage.payload) == prod(storage.payload_dims; init=1) || throw(DimensionMismatch(
        "payload length $(length(storage.payload)) does not match payload dimensions $(storage.payload_dims)",
    ))
    length(storage.payload_dims) == length(storage.payload_strides) || throw(DimensionMismatch(
        "payload_dims length $(length(storage.payload_dims)) does not match payload_strides length $(length(storage.payload_strides))",
    ))
    length(storage.axis_classes) == length(logical_dims) || throw(DimensionMismatch(
        "axis_classes length $(length(storage.axis_classes)) does not match tensor rank $(length(logical_dims))",
    ))
    if !isempty(storage.axis_classes)
        minimum(storage.axis_classes) >= 1 || throw(
            ArgumentError("axis_classes use 1-based payload axes, got $(storage.axis_classes)"),
        )
        maximum(storage.axis_classes) <= length(storage.payload_dims) || throw(
            ArgumentError(
                "axis_classes $(storage.axis_classes) refer to payload rank $(length(storage.payload_dims))",
            ),
        )
    end
    for (axis, payload_axis) in enumerate(storage.axis_classes)
        expected_dim = storage.payload_dims[payload_axis]
        actual_dim = logical_dims[axis]
        actual_dim == expected_dim || throw(DimensionMismatch(
            "logical axis $axis has dimension $actual_dim but payload axis $payload_axis has dimension $expected_dim",
        ))
    end
    if storage.kind === :diagonal
        length(storage.payload_dims) == 1 || throw(DimensionMismatch(
            "diagonal storage requires payload rank 1, got $(length(storage.payload_dims))",
        ))
        all(==(1), storage.axis_classes) || throw(
            ArgumentError("diagonal storage axis_classes must all be 1, got $(storage.axis_classes)"),
        )
    end
    return nothing
end

function _copy_structured_storage(storage::Nothing)
    return nothing
end

function _copy_structured_storage(storage::StructuredTensorStorage{T}) where {T}
    return StructuredTensorStorage{T}(
        storage.kind,
        copy(storage.payload),
        copy(storage.payload_dims),
        copy(storage.payload_strides),
        copy(storage.axis_classes),
    )
end

function _structured_storage_from_tensor(t::Tensor)
    handle = getfield(t, :handle)
    ptr = _backend_handle_ptr(handle)
    storage_kind = _tensor_storage_kind_from_owned_handle(handle)
    storage_kind == _CORE_T4A_STORAGE_KIND_DENSE && return nothing

    scalar_kind = _tensor_scalar_kind_from_owned_handle(handle)
    payload = if scalar_kind == _CORE_T4A_SCALAR_KIND_F64
        _read_payload_f64_from_owned_handle(handle)
    elseif scalar_kind == _CORE_T4A_SCALAR_KIND_C64
        _read_payload_c64_from_owned_handle(handle)
    else
        throw(ArgumentError("Unsupported backend tensor scalar kind $scalar_kind"))
    end

    return StructuredTensorStorage{eltype(payload)}(
        _core_storage_kind_symbol(storage_kind),
        payload,
        _read_core_csize_vector_from_handle(ptr, :t4a_tensor_payload_dims, "payload dimensions"),
        _read_core_cptrdiff_vector_from_handle(ptr, :t4a_tensor_payload_strides, "payload strides"),
        _read_core_csize_vector_from_handle(ptr, :t4a_tensor_axis_classes, "axis classes") .+ 1,
    )
end

function _map_structured_payload(f::Function, storage::Nothing)
    return nothing
end

function _map_structured_payload(f::Function, storage::StructuredTensorStorage)
    payload = f.(storage.payload)
    return StructuredTensorStorage{eltype(payload)}(
        storage.kind,
        payload,
        copy(storage.payload_dims),
        copy(storage.payload_strides),
        copy(storage.axis_classes),
    )
end

"""
    delta(i, j, inds...; T=Float64)

Create a diagonal tensor with payload `ones(T, dim(i))` over equal-dimension
indices. The returned tensor keeps dense `Array` extraction compatible with the
rest of the Julia object model, while backend calls use compact diagonal
payload metadata.
"""
function delta(first_index::Index, second_index::Index, rest::Index...; T::Type=Float64)
    indices = Index[first_index, second_index, rest...]
    diagonal_dim = dim(first_index)
    index_dims = dim.(indices)
    all(==(diagonal_dim), index_dims) || throw(DimensionMismatch(
        "delta indices must have equal dimensions, got $index_dims",
    ))

    payload = ones(T, diagonal_dim)
    data = zeros(T, Tuple(index_dims))
    for n in 1:diagonal_dim
        data[ntuple(Returns(n), length(indices))...] = one(T)
    end
    storage = StructuredTensorStorage{T}(
        :diagonal,
        payload,
        [diagonal_dim],
        [1],
        ones(Int, length(indices)),
    )
    return Tensor(data, indices; structured_storage=storage)
end

"""
    isdiag(t)

Return `true` when `t` is backed by compact diagonal storage metadata.
"""
isdiag(t::Tensor) = _tensor_storage_kind_from_owned_handle(getfield(t, :handle)) == _CORE_T4A_STORAGE_KIND_DIAGONAL

"""
    structured_storage_info(t)

Return storage metadata for `t` as a named tuple. `axis_classes` are reported
with Julia's 1-based axis numbering.
"""
function structured_storage_info(t::Tensor)
    storage = _structured_storage_from_tensor(t)
    if storage === nothing
        data = copy_data(t)
        return (;
            kind=:dense,
            dtype=eltype(t),
            logical_dims=dims(t),
            payload_dims=dims(t),
            payload_strides=Tuple(strides(data)),
            payload_length=length(data),
            axis_classes=Tuple(1:rank(t)),
        )
    end
    return (;
        kind=storage.kind,
        dtype=eltype(t),
        logical_dims=dims(t),
        payload_dims=Tuple(storage.payload_dims),
        payload_strides=Tuple(storage.payload_strides),
        payload_length=length(storage.payload),
        axis_classes=Tuple(storage.axis_classes),
    )
end

"""
    structured_payload(t)

Return a copy of the compact storage payload for `t`. Dense tensors return
their column-major dense payload.
"""
function structured_payload(t::Tensor)
    storage = _structured_storage_from_tensor(t)
    storage === nothing && return vec(copy_data(t))
    return copy(storage.payload)
end
