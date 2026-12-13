function _read_core_csize_vector_from_handle(ptr::Ptr{Cvoid}, symbol::Symbol, context::AbstractString)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend tensor $context")

    values = Vector{Csize_t}(undef, Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Csize_t}),
        ptr,
        values,
        length(values),
        out_len,
    )
    _core_check_backend_status(status, "copying backend tensor $context")
    return Int.(values)
end

function _tensor_dims_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    ptr == C_NULL && throw(ArgumentError("Tensor has no backend handle"))
    return Tuple(_read_core_csize_vector_from_handle(ptr, :t4a_tensor_dims, "dimensions"))
end

function _tensor_scalar_kind_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    ptr == C_NULL && throw(ArgumentError("Tensor has no backend handle"))
    out_kind = Ref{Cint}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_scalar_kind),
        Cint,
        (Ptr{Cvoid}, Ref{Cint}),
        ptr,
        out_kind,
    )
    _core_check_backend_status(status, "querying backend tensor scalar kind")
    return out_kind[]
end

function _tensor_storage_kind_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    ptr == C_NULL && throw(ArgumentError("Tensor has no backend handle"))
    out_kind = Ref{Cint}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_storage_kind),
        Cint,
        (Ptr{Cvoid}, Ref{Cint}),
        ptr,
        out_kind,
    )
    _core_check_backend_status(status, "querying backend tensor storage kind")
    return out_kind[]
end

function _core_storage_kind_symbol(kind::Cint)
    kind == _CORE_T4A_STORAGE_KIND_DENSE && return :dense
    kind == _CORE_T4A_STORAGE_KIND_DIAGONAL && return :diagonal
    kind == _CORE_T4A_STORAGE_KIND_STRUCTURED && return :structured
    throw(ArgumentError("Unsupported backend storage kind $kind"))
end

function _read_dense_f64_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_dense_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend dense tensor data")

    dense = Vector{Float64}(undef, Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_dense_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        dense,
        length(dense),
        out_len,
    )
    _core_check_backend_status(status, "copying backend dense tensor data")
    return dense
end

function _read_core_cptrdiff_vector_from_handle(ptr::Ptr{Cvoid}, symbol::Symbol, context::AbstractString)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Cptrdiff_t}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend tensor $context")

    values = Vector{Cptrdiff_t}(undef, Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), symbol),
        Cint,
        (Ptr{Cvoid}, Ptr{Cptrdiff_t}, Csize_t, Ref{Csize_t}),
        ptr,
        values,
        length(values),
        out_len,
    )
    _core_check_backend_status(status, "copying backend tensor $context")
    return Int.(values)
end

function _read_payload_f64_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_payload_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend tensor payload data")

    payload = Vector{Float64}(undef, Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_payload_f64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        payload,
        length(payload),
        out_len,
    )
    _core_check_backend_status(status, "copying backend tensor payload data")
    return payload
end

function _read_payload_c64_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_payload_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend tensor payload data")

    raw = Vector{Float64}(undef, 2 * Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_payload_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        raw,
        Int(out_len[]),
        out_len,
    )
    _core_check_backend_status(status, "copying backend tensor payload data")

    payload = Vector{ComplexF64}(undef, Int(out_len[]))
    for n in eachindex(payload)
        payload[n] = ComplexF64(raw[2n-1], raw[2n])
    end
    return payload
end

function _read_dense_c64_from_owned_handle(handle)
    ptr = _backend_handle_ptr(handle)
    out_len = Ref{Csize_t}(0)
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_dense_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        C_NULL,
        0,
        out_len,
    )
    _core_check_backend_status(status, "querying backend dense tensor data")

    raw = Vector{Float64}(undef, 2 * Int(out_len[]))
    status = ccall(
        Libdl.dlsym(require_backend(), :t4a_tensor_copy_dense_c64),
        Cint,
        (Ptr{Cvoid}, Ptr{Float64}, Csize_t, Ref{Csize_t}),
        ptr,
        raw,
        Int(out_len[]),
        out_len,
    )
    _core_check_backend_status(status, "copying backend dense tensor data")

    dense = Vector{ComplexF64}(undef, Int(out_len[]))
    for n in eachindex(dense)
        dense[n] = ComplexF64(raw[2n-1], raw[2n])
    end
    return dense
end

function _copy_data_from_handle(handle, ::Type{T}, ::Val{N}, tensor_dims::Tuple) where {T,N}
    scalar_kind = _tensor_scalar_kind_from_owned_handle(handle)
    dense = if scalar_kind == _CORE_T4A_SCALAR_KIND_F64
        _read_dense_f64_from_owned_handle(handle)
    elseif scalar_kind == _CORE_T4A_SCALAR_KIND_C64
        _read_dense_c64_from_owned_handle(handle)
    else
        throw(ArgumentError("Unsupported backend tensor scalar kind $scalar_kind"))
    end
    return convert(Array{T,N}, reshape(dense, tensor_dims))
end
