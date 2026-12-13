struct StructuredTensorStorage{T}
    kind::Symbol
    payload::Vector{T}
    payload_dims::Vector{Int}
    payload_strides::Vector{Int}
    axis_classes::Vector{Int}
end

mutable struct TensorHandle
    ptr::Ptr{Cvoid}
    function TensorHandle(ptr::Ptr{Cvoid}; owned::Bool=true)
        ptr == C_NULL && throw(ArgumentError("TensorHandle cannot wrap C_NULL"))
        handle = new(ptr)
        owned && finalizer(_release_owned_tensor_handle, handle)
        return handle
    end
end

function Base.deepcopy_internal(::TensorHandle, ::IdDict)
    throw(ArgumentError(
        "TensorHandle cannot be deep-copied directly because it owns a backend pointer. Deep-copy the containing Tensor instead.",
    ))
end

function _release_owned_tensor_handle(handle::TensorHandle)
    ptr = handle.ptr
    ptr == C_NULL && return nothing
    handle.ptr = C_NULL
    try
        ccall(Libdl.dlsym(require_backend(), :t4a_tensor_release), Cvoid, (Ptr{Cvoid},), ptr)
    catch
        return nothing
    end
    return nothing
end

_backend_handle_ptr(handle::Nothing) = C_NULL
_backend_handle_ptr(handle::Ptr{Cvoid}) = handle
_backend_handle_ptr(handle::TensorHandle) = handle.ptr

const _CORE_T4A_SUCCESS = Cint(0)
const _CORE_T4A_SCALAR_KIND_F64 = Cint(0)
const _CORE_T4A_SCALAR_KIND_C64 = Cint(1)
const _CORE_T4A_STORAGE_KIND_DENSE = Cint(0)
const _CORE_T4A_STORAGE_KIND_DIAGONAL = Cint(1)
const _CORE_T4A_STORAGE_KIND_STRUCTURED = Cint(2)

_core_t4a(symbol::Symbol) = Libdl.dlsym(require_backend(), symbol)

function _core_last_backend_error_message()
    out_len = Ref{Csize_t}(0)
    status = ccall(
        _core_t4a(:t4a_last_error_message),
        Cint,
        (Ptr{UInt8}, Csize_t, Ref{Csize_t}),
        C_NULL,
        0,
        out_len,
    )
    status == _CORE_T4A_SUCCESS || return "backend error (status $status)"
    out_len[] == 0 && return "backend error"

    buffer = Vector{UInt8}(undef, Int(out_len[]))
    status = ccall(
        _core_t4a(:t4a_last_error_message),
        Cint,
        (Ptr{UInt8}, Csize_t, Ref{Csize_t}),
        buffer,
        length(buffer),
        out_len,
    )
    status == _CORE_T4A_SUCCESS || return "backend error (status $status)"
    nul = findfirst(==(0x00), buffer)
    return nul === nothing ? String(buffer) : String(buffer[1:(nul - 1)])
end

function _core_check_backend_status(status::Integer, context::AbstractString)
    status == _CORE_T4A_SUCCESS && return nothing
    message = _core_last_backend_error_message()
    lowered = lowercase(message)
    if occursin("dimension", lowered) || occursin("mismatch", lowered)
        throw(DimensionMismatch("$context failed: $message"))
    end
    throw(ArgumentError("$context failed: $message"))
end

function _core_release_index_handle(ptr::Ptr{Cvoid})
    ptr == C_NULL && return nothing
    ccall(_core_t4a(:t4a_index_release), Cvoid, (Ptr{Cvoid},), ptr)
    return nothing
end

function _core_new_index_handle(index::Index)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    status = ccall(
        _core_t4a(:t4a_index_new_with_id),
        Cint,
        (Csize_t, UInt64, Cstring, Int64, Ref{Ptr{Cvoid}}),
        dim(index),
        id(index),
        join(tags(index), ","),
        plev(index),
        out,
    )
    _core_check_backend_status(status, "creating backend index $index")
    return out[]
end

function _core_interleaved_complex_data(data)
    raw = Vector{Float64}(undef, 2 * length(data))
    for (n, value) in enumerate(data)
        z = ComplexF64(value)
        raw[2n-1] = real(z)
        raw[2n] = imag(z)
    end
    return raw
end

function _core_new_dense_tensor_handle_from_array(data::Array, indices::Vector{Index}, scalar_kind::Symbol, index_handles)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    if scalar_kind === :f64
        dense = convert(Array{Float64,ndims(data)}, data)
        status = ccall(
            _core_t4a(:t4a_tensor_new_dense_f64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            length(indices),
            index_handles,
            dense,
            length(dense),
            out,
        )
        _core_check_backend_status(status, "creating dense backend tensor")
        return out[]
    elseif scalar_kind === :c64
        dense = _core_interleaved_complex_data(data)
        status = ccall(
            _core_t4a(:t4a_tensor_new_dense_c64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            length(indices),
            index_handles,
            dense,
            length(data),
            out,
        )
        _core_check_backend_status(status, "creating dense backend tensor")
        return out[]
    end
    throw(ArgumentError("Tensor supports only real or complex dense arrays for backend construction, got eltype $(eltype(data))"))
end

function _core_new_structured_tensor_handle_from_storage(
    storage::StructuredTensorStorage,
    tensor_rank::Int,
    scalar_kind::Symbol,
    index_handles,
)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    if storage.kind === :diagonal
        if scalar_kind === :f64
            payload = Float64.(storage.payload)
            status = ccall(
                _core_t4a(:t4a_tensor_new_diag_f64),
                Cint,
                (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
                tensor_rank,
                index_handles,
                payload,
                length(payload),
                out,
            )
        elseif scalar_kind === :c64
            payload = _core_interleaved_complex_data(storage.payload)
            status = ccall(
                _core_t4a(:t4a_tensor_new_diag_c64),
                Cint,
                (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
                tensor_rank,
                index_handles,
                payload,
                length(storage.payload),
                out,
            )
        else
            throw(ArgumentError("Unknown scalar kind $scalar_kind"))
        end
        _core_check_backend_status(status, "creating diagonal backend tensor")
        return out[]
    elseif storage.kind === :structured
        payload_dims = Csize_t.(storage.payload_dims)
        payload_strides = Cptrdiff_t.(storage.payload_strides)
        axis_classes = Csize_t.(storage.axis_classes .- 1)
        if scalar_kind === :f64
            payload = Float64.(storage.payload)
            status = ccall(
                _core_t4a(:t4a_tensor_new_structured_f64),
                Cint,
                (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Cptrdiff_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Ptr{Cvoid}}),
                tensor_rank,
                index_handles,
                payload,
                length(payload),
                payload_dims,
                length(payload_dims),
                payload_strides,
                length(payload_strides),
                axis_classes,
                length(axis_classes),
                out,
            )
        elseif scalar_kind === :c64
            payload = _core_interleaved_complex_data(storage.payload)
            status = ccall(
                _core_t4a(:t4a_tensor_new_structured_c64),
                Cint,
                (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Cptrdiff_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Ptr{Cvoid}}),
                tensor_rank,
                index_handles,
                payload,
                length(storage.payload),
                payload_dims,
                length(payload_dims),
                payload_strides,
                length(payload_strides),
                axis_classes,
                length(axis_classes),
                out,
            )
        else
            throw(ArgumentError("Unknown scalar kind $scalar_kind"))
        end
        _core_check_backend_status(status, "creating structured backend tensor")
        return out[]
    end
    throw(ArgumentError("Unknown structured storage kind $(storage.kind)"))
end

function _core_new_tensor_handle_from_array(
    data::Array,
    indices::Vector{Index},
    structured_storage::Union{Nothing,StructuredTensorStorage},
)
    scalar_kind = eltype(data) <: Real ? :f64 : eltype(data) <: Complex ? :c64 :
        throw(ArgumentError("Tensor supports only real or complex arrays, got eltype $(eltype(data))"))
    index_handles = Ptr{Cvoid}[]
    try
        for index in indices
            push!(index_handles, _core_new_index_handle(index))
        end
        if structured_storage === nothing
            return _core_new_dense_tensor_handle_from_array(data, indices, scalar_kind, index_handles)
        end
        return _core_new_structured_tensor_handle_from_storage(structured_storage, length(indices), scalar_kind, index_handles)
    finally
        for handle in index_handles
            _core_release_index_handle(handle)
        end
    end
end
