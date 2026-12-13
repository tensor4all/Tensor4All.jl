function _read_dense_f64_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_copy_dense_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend dense tensor data")

    dense = Vector{Float64}(undef, Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_copy_dense_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        dense,
        length(dense),
        out_len,
    )
    _check_backend_status(status, "copying backend dense tensor data")
    return dense
end

function _read_dense_c64_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_copy_dense_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend dense tensor data")

    raw = Vector{Float64}(undef, 2 * Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_copy_dense_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        raw,
        Int(out_len[]),
        out_len,
    )
    _check_backend_status(status, "copying backend dense tensor data")

    dense = Vector{ComplexF64}(undef, Int(out_len[]))
    for n in eachindex(dense)
        dense[n] = ComplexF64(raw[2n-1], raw[2n])
    end
    return dense
end

function _read_payload_f64_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_copy_payload_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor payload data")

    payload = Vector{Float64}(undef, Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_copy_payload_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        payload,
        length(payload),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor payload data")
    return payload
end

function _read_payload_c64_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_copy_payload_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor payload data")

    raw = Vector{Float64}(undef, 2 * Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_copy_payload_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        raw,
        Int(out_len[]),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor payload data")

    payload = Vector{ComplexF64}(undef, Int(out_len[]))
    for n in eachindex(payload)
        payload[n] = ComplexF64(raw[2n-1], raw[2n])
    end
    return payload
end

function _structured_storage_from_handle(ptr::Ptr{Cvoid}, scalar_kind::Cint)
    storage_kind = _tensor_storage_kind_from_handle(ptr)
    storage_kind == _T4A_STORAGE_KIND_DENSE && return nothing

    kind = _storage_kind_symbol(storage_kind)
    payload_dims = _tensor_payload_dims_from_handle(ptr)
    payload_strides = _tensor_payload_strides_from_handle(ptr)
    axis_classes = _tensor_axis_classes_from_handle(ptr) .+ 1
    if scalar_kind == _T4A_SCALAR_KIND_F64
        payload = _read_payload_f64_from_handle(ptr)
    elseif scalar_kind == _T4A_SCALAR_KIND_C64
        payload = _read_payload_c64_from_handle(ptr)
    else
        throw(ArgumentError("Unsupported backend scalar kind $scalar_kind"))
    end
    return StructuredTensorStorage{eltype(payload)}(
        kind,
        payload,
        payload_dims,
        payload_strides,
        axis_classes,
    )
end

function _tensor_from_handle(ptr::Ptr{Cvoid})
    dims = _tensor_dims_from_handle(ptr)
    indices = _tensor_indices_from_handle(ptr)
    scalar_kind = _tensor_scalar_kind_from_handle(ptr)

    if scalar_kind == _T4A_SCALAR_KIND_F64
        dense = _read_dense_f64_from_handle(ptr)
    elseif scalar_kind == _T4A_SCALAR_KIND_C64
        dense = _read_dense_c64_from_handle(ptr)
    else
        throw(ArgumentError("Unsupported backend scalar kind $scalar_kind"))
    end

    data = copy(reshape(dense, Tuple(dims)))
    return Tensor(data, indices; structured_storage=_structured_storage_from_handle(ptr, scalar_kind))
end

function _lazy_tensor_from_owned_handle(ptr::Ptr{Cvoid})
    dims = _tensor_dims_from_handle(ptr)
    indices = _tensor_indices_from_handle(ptr)
    scalar_kind = _tensor_scalar_kind_from_handle(ptr)
    T = if scalar_kind == _T4A_SCALAR_KIND_F64
        Float64
    elseif scalar_kind == _T4A_SCALAR_KIND_C64
        ComplexF64
    else
        throw(ArgumentError("Unsupported backend scalar kind $scalar_kind"))
    end
    return _tensor_from_backend_handle(
        TensorHandle(ptr),
        indices,
        T,
        Val(length(dims));
        structured_storage=_structured_storage_from_handle(ptr, scalar_kind),
    )
end
