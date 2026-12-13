import LinearAlgebra: qr, svd

function _tensor_scalar_kind(tensors::Tensor...)
    any_complex = false
    for tensor in tensors
        T = eltype(tensor)
        if T <: Real
            continue
        elseif T <: Complex
            any_complex = true
        else
            throw(ArgumentError("backend tensor operations support only real or complex tensors, got eltype $T"))
        end
    end
    return any_complex ? :c64 : :f64
end

_tensor_networks_module() = getfield(@__MODULE__, :TensorNetworks)

function _validate_tensor_left_inds(t::Tensor, left_inds::Vector{Index})
    isempty(left_inds) && throw(ArgumentError("left_inds must not be empty"))
    length(unique(left_inds)) == length(left_inds) || throw(
        ArgumentError("left_inds must not contain duplicates, got $left_inds"),
    )

    tensor_inds = inds(t)
    for idx in left_inds
        idx in tensor_inds || throw(
            ArgumentError("Index $idx not found in tensor indices $tensor_inds"),
        )
    end
    length(left_inds) == rank(t) && throw(ArgumentError("left_inds must not contain all indices"))
    return tensor_inds
end

function _validate_truncation_controls(;
    threshold::Union{Nothing,Real}=nothing,
    maxdim::Union{Nothing,Integer}=nothing,
)
    if threshold !== nothing
        threshold >= 0 || throw(ArgumentError("threshold must be nonnegative or nothing, got $threshold"))
    end
    if maxdim !== nothing
        maxdim >= 0 || throw(ArgumentError("maxdim must be nonnegative or nothing, got $maxdim"))
    end
    return nothing
end

"""
    contract(a, b)

Contract two tensors over shared indices using the Rust backend.

Shared indices (matching by identity) are summed over. The result tensor
has the remaining (uncontracted) indices.
"""
function contract(a::Tensor, b::Tensor)
    scalar_kind = _tensor_scalar_kind(a, b)
    tn = _tensor_networks_module()
    a_handle = C_NULL
    b_handle = C_NULL
    result_handle = C_NULL

    try
        a_handle = tn._new_tensor_handle(a, scalar_kind)
        b_handle = tn._new_tensor_handle(b, scalar_kind)

        out = Ref{Ptr{Cvoid}}(C_NULL)
        status = ccall(
            tn._t4a(:t4a_tensor_contract),
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
            a_handle,
            b_handle,
            out,
        )
        tn._check_backend_status(status, "contracting tensors")
        result_handle = out[]
        result = tn._lazy_tensor_from_owned_handle(result_handle)
        result_handle = C_NULL
        return result
    finally
        tn._release_tensor_handle(result_handle)
        tn._release_tensor_handle(b_handle)
        tn._release_tensor_handle(a_handle)
    end
end

"""
    svd(t, left_inds; threshold=0.0, maxdim=0, svd_policy=nothing)

Compute a backend SVD of `t`, grouping `left_inds` as the left partition.

Truncation: `threshold` is the numeric amount; `svd_policy` chooses the
strategy (falls back to `TensorNetworks.default_svd_policy()` when `nothing`).
`threshold == 0` disables SVD-based truncation; `maxdim` caps the retained
rank independently.
"""
function svd(
    t::Tensor,
    left_inds::Vector{Index};
    threshold::Union{Nothing,Real}=nothing,
    maxdim::Union{Nothing,Integer}=nothing,
    svd_policy=nothing,
)
    _validate_tensor_left_inds(t, left_inds)
    _validate_truncation_controls(; threshold, maxdim)

    scalar_kind = _tensor_scalar_kind(t)
    tn = _tensor_networks_module()
    threshold_value = tn._normalize_threshold(threshold)
    maxdim_value = tn._normalize_maxdim(maxdim)
    t_handle = C_NULL
    left_handles = Ptr{Cvoid}[]
    u_handle = C_NULL
    s_handle = C_NULL
    v_handle = C_NULL

    ffi_policy = tn._resolve_svd_policy(; threshold=threshold_value, svd_policy)

    try
        t_handle = tn._new_tensor_handle(t, scalar_kind)
        for idx in left_inds
            push!(left_handles, tn._new_index_handle(idx))
        end

        out_u = Ref{Ptr{Cvoid}}(C_NULL)
        out_s = Ref{Ptr{Cvoid}}(C_NULL)
        out_v = Ref{Ptr{Cvoid}}(C_NULL)
        status = tn._with_svd_policy_ptr(ffi_policy) do policy_ptr
            ccall(
                tn._t4a(:t4a_tensor_svd),
                Cint,
                (
                    Ptr{Cvoid},
                    Ptr{Ptr{Cvoid}},
                    Csize_t,
                    Ptr{Cvoid},
                    Csize_t,
                    Ref{Ptr{Cvoid}},
                    Ref{Ptr{Cvoid}},
                    Ref{Ptr{Cvoid}},
                ),
                t_handle,
                left_handles,
                Csize_t(length(left_handles)),
                policy_ptr,
                Csize_t(maxdim_value),
                out_u,
                out_s,
                out_v,
            )
        end
        tn._check_backend_status(status, "computing tensor SVD")
        u_handle = out_u[]
        s_handle = out_s[]
        v_handle = out_v[]
        u = tn._tensor_from_handle(u_handle)
        s = tn._tensor_from_handle(s_handle)
        v = tn._tensor_from_handle(v_handle)

        # Align V's surviving bond index with S so U * S * dag(V) reconstructs.
        v_inds = inds(v)
        s_inds = inds(s)
        v = Tensor(
            copy_data(v),
            replaceind(v_inds, last(v_inds), last(s_inds)),
        )
        return (u, s, v)
    finally
        tn._release_tensor_handle(v_handle)
        tn._release_tensor_handle(s_handle)
        tn._release_tensor_handle(u_handle)
        for handle in reverse(left_handles)
            tn._release_index_handle(handle)
        end
        tn._release_tensor_handle(t_handle)
    end
end

svd(t::Tensor, left_inds::Index...; kwargs...) = svd(t, collect(left_inds); kwargs...)

"""
    qr(t, left_inds; rtol=0.0)

Compute a backend QR decomposition of `t`, grouping `left_inds` as the left
partition.

`rtol` is the relative tolerance passed to the C API (`t4a_tensor_qr`). The
backend treats `rtol == 0.0` as the sentinel for exact QR (no rank truncation).
`rtol` must be finite and non-negative.
"""
function qr(t::Tensor, left_inds::Vector{Index}; rtol::Real=0.0)
    _validate_tensor_left_inds(t, left_inds)
    isfinite(rtol) || throw(ArgumentError("rtol must be finite, got $rtol"))
    rtol >= 0 || throw(ArgumentError("rtol must be nonnegative, got $rtol"))

    scalar_kind = _tensor_scalar_kind(t)
    tn = _tensor_networks_module()
    t_handle = C_NULL
    left_handles = Ptr{Cvoid}[]
    q_handle = C_NULL
    r_handle = C_NULL

    try
        t_handle = tn._new_tensor_handle(t, scalar_kind)
        for idx in left_inds
            push!(left_handles, tn._new_index_handle(idx))
        end

        out_q = Ref{Ptr{Cvoid}}(C_NULL)
        out_r = Ref{Ptr{Cvoid}}(C_NULL)
        status = ccall(
            tn._t4a(:t4a_tensor_qr),
            Cint,
            (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Csize_t, Cdouble, Ref{Ptr{Cvoid}}, Ref{Ptr{Cvoid}}),
            t_handle,
            left_handles,
            Csize_t(length(left_handles)),
            Cdouble(rtol),
            out_q,
            out_r,
        )
        tn._check_backend_status(status, "computing tensor QR")
        q_handle = out_q[]
        r_handle = out_r[]
        return (tn._tensor_from_handle(q_handle), tn._tensor_from_handle(r_handle))
    finally
        tn._release_tensor_handle(r_handle)
        tn._release_tensor_handle(q_handle)
        for handle in reverse(left_handles)
            tn._release_index_handle(handle)
        end
        tn._release_tensor_handle(t_handle)
    end
end

qr(t::Tensor, left_inds::Index...; kwargs...) = qr(t, collect(left_inds); kwargs...)
