"""
    affine_operator(r, a_num, a_den, b_num, b_den; bc=:periodic)

Construct a single-variable quantics **forward** affine operator materialized
as a `TensorNetworks.LinearOperator`. Maps a state `g(x)` of one variable to
`f(y) = g((y - b) / a)` by applying the coordinate map `y = a * x + b`
(`a = a_num / a_den`, `b = b_num / b_den`).

To obtain the pullback operator `f(y) = g(a * y + b)` call `transpose` on the
returned operator; the pullback is exactly the transpose of the forward
operator. The boundary condition `bc` is one of `:periodic`, `:antiperiodic`,
or `:open`.
"""
function affine_operator(
    r::Integer,
    a_num::Integer,
    a_den::Integer,
    b_num::Integer,
    b_den::Integer;
    bc::Symbol=:periodic,
)
    layout_handle = _new_univariate_layout(r)
    try
        return _materialize_affine(
            layout_handle,
            Int64[a_num],
            Int64[a_den],
            Int64[b_num],
            Int64[b_den],
            1,
            1,
            Symbol[bc],
            "materializing affine operator",
        )
    finally
        _release_qtt_layout_handle(layout_handle)
    end
end

"""
    affine_operator_multivar(r, a_num, a_den, b_num, b_den, m, n;
                             bc=fill(:periodic, m))

Multi-variable forward affine operator. Applies the coordinate map
`y = A * x + b`, where:

- `A` is an `M × N` rational matrix supplied in column-major order through
  the parallel arrays `a_num`, `a_den` (each of length `m * n`).
- `b` is the `M`-dimensional translation vector through `b_num`, `b_den`
  (each of length `m`).
- `bc` is the per-output-dimension boundary condition (`Vector{Symbol}` of
  length `m`); each entry is one of `:periodic`, `:antiperiodic`, or `:open`.

The layout uses `max(m, n)` variables of `r` bits each (Fused). To obtain the
pullback `f(y) = g(A * y + b)` call `transpose` on the returned operator.
"""
function affine_operator_multivar(
    r::Integer,
    a_num::AbstractVector{<:Integer},
    a_den::AbstractVector{<:Integer},
    b_num::AbstractVector{<:Integer},
    b_den::AbstractVector{<:Integer},
    m::Integer,
    n::Integer;
    bc::AbstractVector{Symbol}=fill(:periodic, m),
)
    _require_positive_integer("m", m)
    _require_positive_integer("n", n)
    layout_handle = _new_multivar_layout(r, max(Int(m), Int(n)))
    try
        return _materialize_affine(
            layout_handle,
            a_num,
            a_den,
            b_num,
            b_den,
            m,
            n,
            bc,
            "materializing multivar affine operator",
        )
    finally
        _release_qtt_layout_handle(layout_handle)
    end
end

"""
    affine_pullback_operator(r, a_num, a_den, b_num, b_den; bc=:periodic)

Construct a single-variable quantics **affine pullback** operator
materialized as a `TensorNetworks.LinearOperator`.

The pullback maps a source state `g(x)` of one variable to a target
state `f(y) = g(a * y + b)`, with `a = a_num / a_den` and `b = b_num / b_den`
expressed as exact rationals. Implemented as the transpose of the forward
affine operator (the pullback is exactly the transpose of the forward
operator). The boundary condition `bc` is one of `:periodic`, `:antiperiodic`,
or `:open`.
"""
function affine_pullback_operator(
    r::Integer,
    a_num::Integer,
    a_den::Integer,
    b_num::Integer,
    b_den::Integer;
    bc::Symbol=:periodic,
)
    return transpose(affine_operator(r, a_num, a_den, b_num, b_den; bc=bc))
end

"""
    affine_pullback_operator_multivar(r, a_num, a_den, b_num, b_den, m, n;
                                      bc=fill(:periodic, m))

Multi-variable affine pullback operator. Maps a source state
`g(x_1, ..., x_M)` to `f(y_1, ..., y_N) = g(A * y + b)`. See
[`affine_operator_multivar`](@ref) for parameter semantics; the pullback is
returned as the transpose of the forward operator.
"""
function affine_pullback_operator_multivar(
    r::Integer,
    a_num::AbstractVector{<:Integer},
    a_den::AbstractVector{<:Integer},
    b_num::AbstractVector{<:Integer},
    b_den::AbstractVector{<:Integer},
    m::Integer,
    n::Integer;
    bc::AbstractVector{Symbol}=fill(:periodic, m),
)
    return transpose(
        affine_operator_multivar(r, a_num, a_den, b_num, b_den, m, n; bc=bc),
    )
end

"""
    binaryop_operator(r, a1, b1, a2, b2; bc1=:periodic, bc2=:periodic)

Construct a quantics binary operator over two variables, materialized as a
`TensorNetworks.LinearOperator`. Coefficients `a1`, `b1`, `a2`, `b2` must fit
in `Int8`.

Semantics: maps `g(x, y)` to
`f(x, y) = g(a1 * x + b1 * y, a2 * x + b2 * y)` (affine pullback with linear
matrix `A = [[a1, b1]; [a2, b2]]` and zero shift).

Implemented as a thin wrapper over [`affine_pullback_operator_multivar`](@ref)
with a zero shift vector; the returned operator uses a Fused QTT layout.
The boundary conditions `bc1` and `bc2` are each one of `:periodic`,
`:antiperiodic`, or `:open`.
"""
function binaryop_operator(
    r::Integer,
    a1::Integer,
    b1::Integer,
    a2::Integer,
    b2::Integer;
    bc1::Symbol=:periodic,
    bc2::Symbol=:periodic,
)
    _require_int8_range("a1", a1)
    _require_int8_range("b1", b1)
    _require_int8_range("a2", a2)
    _require_int8_range("b2", b2)
    return binaryop_operator_multivar(
        r, a1, b1, a2, b2, 2, 1, 2; bc1=bc1, bc2=bc2,
    )
end

"""
    binaryop_operator_multivar(r, a1, b1, a2, b2, nvars, lhs_var, rhs_var;
                               bc1=:periodic, bc2=:periodic)

Multi-variable variant of [`binaryop_operator`](@ref). `lhs_var` and `rhs_var`
are 1-based indices into a layout with `nvars` variables; they must be
distinct. The transformation acts as the 2×2 affine map on variables
`(lhs_var, rhs_var)` and as the identity on every other variable.

Implemented as a thin wrapper over [`affine_pullback_operator_multivar`](@ref)
with an `nvars × nvars` linear matrix that embeds the 2×2 coefficient matrix
at the `(lhs_var, rhs_var)` rows/cols and identity elsewhere.
The boundary conditions `bc1` and `bc2` are each one of `:periodic`,
`:antiperiodic`, or `:open`.
"""
function binaryop_operator_multivar(
    r::Integer,
    a1::Integer,
    b1::Integer,
    a2::Integer,
    b2::Integer,
    nvars::Integer,
    lhs_var::Integer,
    rhs_var::Integer;
    bc1::Symbol=:periodic,
    bc2::Symbol=:periodic,
)
    _require_multivar_target(nvars, lhs_var)
    _require_multivar_target(nvars, rhs_var)
    lhs_var == rhs_var && throw(ArgumentError("lhs_var and rhs_var must be distinct, got $lhs_var"))
    _require_int8_range("a1", a1)
    _require_int8_range("b1", b1)
    _require_int8_range("a2", a2)
    _require_int8_range("b2", b2)

    # Build an nvars x nvars integer matrix A. Initialize to identity.
    # Then overwrite rows (lhs_var, rhs_var) x cols (lhs_var, rhs_var)
    # with [[a1, b1]; [a2, b2]].
    n = Int(nvars)
    A_num = zeros(Int, n, n)
    for i in 1:n
        A_num[i, i] = 1
    end
    A_num[lhs_var, lhs_var] = a1
    A_num[lhs_var, rhs_var] = b1
    A_num[rhs_var, lhs_var] = a2
    A_num[rhs_var, rhs_var] = b2

    # Flatten column-major (matches `affine_pullback_operator_multivar`).
    a_num = vec(A_num)
    a_den = ones(Int, n * n)
    b_num = zeros(Int, n)
    b_den = ones(Int, n)

    # Per-source-dimension boundary conditions: bc1/bc2 at the two acted-on
    # rows, periodic elsewhere (identity; bc is immaterial for the identity
    # map but must be a valid symbol).
    bc = fill(:periodic, n)
    bc[lhs_var] = bc1
    bc[rhs_var] = bc2

    return affine_pullback_operator_multivar(
        r, a_num, a_den, b_num, b_den, n, n; bc=bc,
    )
end
