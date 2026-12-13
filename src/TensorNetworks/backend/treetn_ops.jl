"""
    orthogonalize(tt, site; form=:unitary, force=true)

Orthogonalize `tt` to the requested one-based `site`.

# Keyword arguments

- `form`: canonical form. One of `:unitary` (SVD-based, default) or `:lu`.
- `force`: if `true` (default), always re-canonicalize, matching the legacy
  behavior. If `false`, the call is a no-op when the network is already
  canonical at `site` with `form`, and returns an error if it is canonical
  with a different form.
"""
function orthogonalize(tt::TensorTrain, site::Integer; form::Symbol=:unitary, force::Bool=true)
    isempty(tt.data) && throw(ArgumentError("TensorTrain must not be empty"))
    1 <= site <= length(tt) || throw(ArgumentError("site must be in 1:$(length(tt)), got $site"))

    scalar_kind = _promoted_scalar_kind(tt)
    tt_handle = _new_treetn_handle(tt, scalar_kind)
    try
        status = ccall(
            _t4a(:t4a_treetn_orthogonalize),
            Cint,
            (Ptr{Cvoid}, Csize_t, Cint, Cint),
            tt_handle,
            Csize_t(site - 1),
            _canonical_form_code(form),
            Cint(force ? 1 : 0),
        )
        _check_backend_status(status, "orthogonalizing TensorTrain to site $site")
        return _treetn_from_handle(tt_handle)
    finally
        _release_treetn_handle(tt_handle)
    end
end

"""
    truncate(tt; threshold=0.0, maxdim=0, svd_policy=nothing)

Truncate TensorTrain bond dimensions.

# Keyword arguments

- `threshold::Real`: numeric threshold for SVD truncation. Its meaning is
  set by `svd_policy` (or the current default policy if not passed).
  `0.0` (default) disables threshold-based truncation.
- `maxdim::Integer`: hard upper bound on the bond dimension after
  truncation. `0` (default) means no rank cap.
- `svd_policy`: optional [`SvdTruncationPolicy`](@ref). Falls back to
  [`default_svd_policy`](@ref) when `nothing`.

At least one of `threshold > 0` or `maxdim > 0` must hold; otherwise an
`ArgumentError` is thrown.

See also the Truncation Policy chapter of the docs for the eight decision
rules and common presets (including ITensors.jl compatibility).
"""
function truncate(
    tt::TensorTrain;
    threshold::Union{Nothing,Real}=nothing,
    maxdim::Union{Nothing,Integer}=nothing,
    svd_policy::Union{Nothing, SvdTruncationPolicy}=nothing,
)
    isempty(tt.data) && throw(ArgumentError("TensorTrain must not be empty"))
    threshold_value = _normalize_threshold(threshold)
    maxdim_value = _normalize_maxdim(maxdim)
    (threshold_value == 0.0 && maxdim_value == 0) && throw(
        ArgumentError("At least one of threshold or maxdim must be specified"),
    )

    ffi_policy = _resolve_svd_policy(; threshold=threshold_value, svd_policy)

    scalar_kind = _promoted_scalar_kind(tt)
    tt_handle = _new_treetn_handle(tt, scalar_kind)
    try
        status = _with_svd_policy_ptr(ffi_policy) do policy_ptr
            ccall(
                _t4a(:t4a_treetn_truncate),
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
                tt_handle,
                policy_ptr,
                Csize_t(maxdim_value),
            )
        end
        _check_backend_status(status, "truncating TensorTrain")
        return _treetn_from_handle(tt_handle)
    finally
        _release_treetn_handle(tt_handle)
    end
end

"""
    add(a, b; threshold=0.0, maxdim=0, svd_policy=nothing)

Add two TensorTrain chains with the TreeTN backend, optionally applying backend
truncation controls.
"""
function add(
    a::TensorTrain,
    b::TensorTrain;
    threshold::Union{Nothing,Real}=nothing,
    maxdim::Union{Nothing,Integer}=nothing,
    svd_policy::Union{Nothing, SvdTruncationPolicy}=nothing,
)
    _validate_tt_binary(a, b, "add")
    threshold_value = _normalize_threshold(threshold)
    maxdim_value = _normalize_maxdim(maxdim)

    ffi_policy = _resolve_svd_policy(; threshold=threshold_value, svd_policy)

    scalar_kind = _promoted_scalar_kind(a, b)
    a_handle = _new_treetn_handle(a, scalar_kind)
    b_handle = _new_treetn_handle(b, scalar_kind)
    result_handle = C_NULL
    try
        out = Ref{Ptr{Cvoid}}(C_NULL)
        status = _with_svd_policy_ptr(ffi_policy) do policy_ptr
            ccall(
                _t4a(:t4a_treetn_add),
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, Ref{Ptr{Cvoid}}),
                a_handle,
                b_handle,
                policy_ptr,
                Csize_t(maxdim_value),
                out,
            )
        end
        _check_backend_status(status, "adding TensorTrains")
        result_handle = out[]
        return _treetn_from_handle(result_handle)
    finally
        _release_treetn_handle(result_handle)
        _release_treetn_handle(b_handle)
        _release_treetn_handle(a_handle)
    end
end

"""
    dot(a, b)

Return the backend inner product of two TensorTrain chains.
"""
function dot(a::TensorTrain, b::TensorTrain)
    _validate_tt_binary(a, b, "dot")

    scalar_kind = _promoted_scalar_kind(a, b)
    a_handle = _new_treetn_handle(a, scalar_kind)
    b_handle = _new_treetn_handle(b, scalar_kind)
    try
        out_re = Ref{Cdouble}(0.0)
        out_im = Ref{Cdouble}(0.0)
        status = ccall(
            _t4a(:t4a_treetn_inner),
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Ref{Cdouble}),
            a_handle,
            b_handle,
            out_re,
            out_im,
        )
        _check_backend_status(status, "computing TensorTrain inner product")
        return ComplexF64(out_re[], out_im[])
    finally
        _release_treetn_handle(b_handle)
        _release_treetn_handle(a_handle)
    end
end

"""
    inner(a, b)

Alias for [`dot`](@ref) on TensorTrain chains.
"""
inner(a::TensorTrain, b::TensorTrain) = dot(a, b)

function LinearAlgebra.norm(tt::TensorTrain)
    isempty(tt.data) && throw(ArgumentError("TensorTrain must not be empty for norm"))

    tt_handle = _new_treetn_handle(tt, _promoted_scalar_kind(tt))
    try
        out_norm = Ref{Cdouble}(0.0)
        status = ccall(
            _t4a(:t4a_treetn_norm),
            Cint,
            (Ptr{Cvoid}, Ref{Cdouble}),
            tt_handle,
            out_norm,
        )
        _check_backend_status(status, "computing TensorTrain norm")
        return out_norm[]
    finally
        _release_treetn_handle(tt_handle)
    end
end

function Base.isapprox(
    a::TensorTrain,
    b::TensorTrain;
    atol::Real=0,
    rtol::Real=Base.rtoldefault(Float64, Float64, atol),
)
    d = LinearAlgebra.norm(a - b)
    isfinite(d) || error("In `isapprox(a::TensorTrain, b::TensorTrain)`, expected finite `norm(a - b)`, got $d")
    return d <= max(atol, rtol * max(LinearAlgebra.norm(a), LinearAlgebra.norm(b)))
end

"""
    dist(a, b)

Return the Euclidean distance between two TensorTrain chains.
"""
function dist(a::TensorTrain, b::TensorTrain)
    _validate_tt_binary(a, b, "dist")
    aa = dot(a, a)
    bb = dot(b, b)
    ab = dot(a, b)
    return sqrt(abs(aa + bb - 2 * real(ab)))
end

Base.:*(α::Number, tt::TensorTrain) = _treetn_scale(tt, Float64(real(α)), Float64(imag(α)))
Base.:*(tt::TensorTrain, α::Number) = α * tt
Base.:/(tt::TensorTrain, α::Number) = tt * inv(α)
Base.:-(tt::TensorTrain) = _treetn_scale(tt, -1.0, 0.0)
Base.:+(a::TensorTrain, b::TensorTrain) = add(a, b)

function Base.:-(a::TensorTrain, b::TensorTrain)
    _validate_tt_binary(a, b, "subtract")
    return add(a, _treetn_scale(b, -1.0, 0.0))
end
