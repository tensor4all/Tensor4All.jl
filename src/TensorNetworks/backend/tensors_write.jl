function _promoted_scalar_kind(tts::TensorTrain...)
    any_complex = false
    for tt in tts
        for tensor in tt.data
            T = eltype(tensor)
            if T <: Real
                continue
            elseif T <: Complex
                any_complex = true
            else
                throw(ArgumentError("backend apply supports only real or complex tensors, got eltype $T"))
            end
        end
    end
    return any_complex ? :c64 : :f64
end

function _interleaved_complex_data(data)
    raw = Vector{Float64}(undef, 2 * length(data))
    for (n, value) in enumerate(data)
        z = ComplexF64(value)
        raw[2n-1] = real(z)
        raw[2n] = imag(z)
    end
    return raw
end

function _new_dense_tensor_handle(tensor::Tensor, scalar_kind::Symbol, index_handles, out)
    if scalar_kind === :f64
        # convert preserves array shape; broadcasting Float64.(arr) collapses
        # rank-0 arrays to a scalar, which then breaks the Ptr{Float64} ccall.
        tensor_data = copy_data(tensor)
        dense = convert(Array{Float64,ndims(tensor_data)}, tensor_data)
        return ccall(
            _t4a(:t4a_tensor_new_dense_f64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            rank(tensor),
            index_handles,
            dense,
            length(dense),
            out,
        )
    elseif scalar_kind === :c64
        tensor_data = copy_data(tensor)
        dense = _interleaved_complex_data(tensor_data)
        return ccall(
            _t4a(:t4a_tensor_new_dense_c64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            rank(tensor),
            index_handles,
            dense,
            length(tensor_data),
            out,
        )
    end
    throw(ArgumentError("Unknown scalar kind $scalar_kind"))
end

function _new_diagonal_tensor_handle(
    tensor::Tensor,
    storage::StructuredTensorStorage,
    scalar_kind::Symbol,
    index_handles,
    out,
)
    if scalar_kind === :f64
        payload = Float64.(storage.payload)
        return ccall(
            _t4a(:t4a_tensor_new_diag_f64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            rank(tensor),
            index_handles,
            payload,
            length(payload),
            out,
        )
    elseif scalar_kind === :c64
        payload = _interleaved_complex_data(storage.payload)
        return ccall(
            _t4a(:t4a_tensor_new_diag_c64),
            Cint,
            (Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Float64}, Csize_t, Ref{Ptr{Cvoid}}),
            rank(tensor),
            index_handles,
            payload,
            length(storage.payload),
            out,
        )
    end
    throw(ArgumentError("Unknown scalar kind $scalar_kind"))
end

function _new_explicit_structured_tensor_handle(
    tensor::Tensor,
    storage::StructuredTensorStorage,
    scalar_kind::Symbol,
    index_handles,
    out,
)
    payload_dims = Csize_t.(storage.payload_dims)
    payload_strides = Cptrdiff_t.(storage.payload_strides)
    axis_classes = Csize_t.(storage.axis_classes .- 1)

    if scalar_kind === :f64
        payload = Float64.(storage.payload)
        return ccall(
            _t4a(:t4a_tensor_new_structured_f64),
            Cint,
            (
                Csize_t,
                Ptr{Ptr{Cvoid}},
                Ptr{Float64},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ptr{Cptrdiff_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ref{Ptr{Cvoid}},
            ),
            rank(tensor),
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
        payload = _interleaved_complex_data(storage.payload)
        return ccall(
            _t4a(:t4a_tensor_new_structured_c64),
            Cint,
            (
                Csize_t,
                Ptr{Ptr{Cvoid}},
                Ptr{Float64},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ptr{Cptrdiff_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ref{Ptr{Cvoid}},
            ),
            rank(tensor),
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
    end
    throw(ArgumentError("Unknown scalar kind $scalar_kind"))
end

function _new_structured_tensor_handle(
    tensor::Tensor,
    storage::StructuredTensorStorage,
    scalar_kind::Symbol,
    index_handles,
    out,
)
    storage.kind === :diagonal &&
        return _new_diagonal_tensor_handle(tensor, storage, scalar_kind, index_handles, out)
    storage.kind === :structured &&
        return _new_explicit_structured_tensor_handle(tensor, storage, scalar_kind, index_handles, out)
    throw(ArgumentError("Unknown structured storage kind $(storage.kind)"))
end

function _scalar_kind_code(scalar_kind::Symbol)
    scalar_kind === :f64 && return _T4A_SCALAR_KIND_F64
    scalar_kind === :c64 && return _T4A_SCALAR_KIND_C64
    throw(ArgumentError("Unknown scalar kind $scalar_kind"))
end

function _new_tensor_handle(tensor::Tensor, scalar_kind::Symbol)
    existing_handle = _backend_handle_ptr(tensor.backend_handle)
    if existing_handle != C_NULL &&
            _tensor_scalar_kind_from_handle(existing_handle) == _scalar_kind_code(scalar_kind)
        out = Ref{Ptr{Cvoid}}(C_NULL)
        status = ccall(
            _t4a(:t4a_tensor_clone),
            Cint,
            (Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
            existing_handle,
            out,
        )
        _check_backend_status(status, "cloning backend tensor")
        return out[]
    end

    index_handles = Ptr{Cvoid}[]
    try
        for index in inds(tensor)
            push!(index_handles, _new_index_handle(index))
        end

        out = Ref{Ptr{Cvoid}}(C_NULL)
        storage = _structured_storage_from_tensor(tensor)
        if storage === nothing
            status = _new_dense_tensor_handle(tensor, scalar_kind, index_handles, out)
        else
            status = _new_structured_tensor_handle(tensor, storage, scalar_kind, index_handles, out)
        end

        _check_backend_status(status, "creating backend tensor")
        return out[]
    finally
        for handle in index_handles
            _release_index_handle(handle)
        end
    end
end
