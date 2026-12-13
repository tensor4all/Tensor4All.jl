function _tensor_indices_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_indices),
        Cint,
        (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor indices")

    handles = Vector{Ptr{Cvoid}}(undef, Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_indices),
        Cint,
        (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t, Ref{Csize_t}),
        ptr,
        handles,
        length(handles),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor indices")

    indices = Index[]
    try
        for handle in handles
            push!(indices, _index_from_handle(handle))
        end
    finally
        for handle in handles
            _release_index_handle(handle)
        end
    end
    return indices
end

function _tensor_dims_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_dims),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor dimensions")

    dims = Vector{Csize_t}(undef, Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_dims),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        dims,
        length(dims),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor dimensions")
    return Int.(dims)
end

function _tensor_scalar_kind_from_handle(ptr::Ptr{Cvoid})
    out_kind = Ref{Cint}(0)
    status = ccall(_t4a(:t4a_tensor_scalar_kind), Cint, (Ptr{Cvoid}, Ref{Cint}), ptr, out_kind)
    _check_backend_status(status, "querying backend tensor scalar kind")
    return out_kind[]
end

function _tensor_storage_kind_from_handle(ptr::Ptr{Cvoid})
    out_kind = Ref{Cint}(0)
    status = ccall(_t4a(:t4a_tensor_storage_kind), Cint, (Ptr{Cvoid}, Ref{Cint}), ptr, out_kind)
    _check_backend_status(status, "querying backend tensor storage kind")
    return out_kind[]
end

function _storage_kind_symbol(kind::Cint)
    kind == _T4A_STORAGE_KIND_DENSE && return :dense
    kind == _T4A_STORAGE_KIND_DIAGONAL && return :diagonal
    kind == _T4A_STORAGE_KIND_STRUCTURED && return :structured
    throw(ArgumentError("Unsupported backend storage kind $kind"))
end

function _read_csize_vector_from_handle(ptr::Ptr{Cvoid}, symbol::Symbol, context::AbstractString)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor $context")

    values = Vector{Csize_t}(undef, Int(out_len[]))
    status = ccall(
        _t4a(symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        values,
        length(values),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor $context")
    return Int.(values)
end

function _tensor_payload_dims_from_handle(ptr::Ptr{Cvoid})
    return _read_csize_vector_from_handle(ptr, :t4a_tensor_payload_dims, "payload dimensions")
end

function _tensor_axis_classes_from_handle(ptr::Ptr{Cvoid})
    return _read_csize_vector_from_handle(ptr, :t4a_tensor_axis_classes, "axis classes")
end

function _tensor_payload_strides_from_handle(ptr::Ptr{Cvoid})
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _t4a(:t4a_tensor_payload_strides),
        Cint,
        (Ptr{Cvoid}, Ptr{Cptrdiff_t}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _check_backend_status(status, "querying backend tensor payload strides")

    strides = Vector{Cptrdiff_t}(undef, Int(out_len[]))
    status = ccall(
        _t4a(:t4a_tensor_payload_strides),
        Cint,
        (Ptr{Cvoid}, Ptr{Cptrdiff_t}, Csize_t, Ref{Csize_t}),
        ptr,
        strides,
        length(strides),
        out_len,
    )
    _check_backend_status(status, "copying backend tensor payload strides")
    return Int.(strides)
end
