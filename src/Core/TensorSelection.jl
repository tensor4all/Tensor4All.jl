struct OneHotTensor{T}
    index::Index
    value::Int
end

"""
    onehot(index => value; T=Float64)

Create a lazy one-hot tensor over `index` at the 1-based position `value`.
Contractions with tensors containing `index` slice the tensor instead of
materializing a dense basis vector.
"""
function onehot(index_value::Pair{Index,<:Integer}; T::Type=Float64)
    index = first(index_value)
    value = Int(last(index_value))
    1 <= value <= dim(index) || throw(ArgumentError(
        "onehot index value must be in 1:$(dim(index)), got $value",
    ))
    return OneHotTensor{T}(index, value)
end

inds(oh::OneHotTensor) = [oh.index]
rank(::OneHotTensor) = 1
dims(oh::OneHotTensor) = (dim(oh.index),)
Base.eltype(::OneHotTensor{T}) where {T} = T

function Tensor(oh::OneHotTensor{T}) where {T}
    data = zeros(T, dim(oh.index))
    data[oh.value] = one(T)
    return Tensor(data, [oh.index])
end

"""
    selectinds(t, selections...)
    selectinds(t, indices, values)

Fix one or more indices of `t` at 1-based coordinates and return the remaining
tensor. The selection is performed by the backend and materializes dense Julia
data only when the result is inspected as an array.
"""
function selectinds(
    t::Tensor,
    selected_indices::AbstractVector{<:Index},
    values::AbstractVector{<:Integer},
)
    length(selected_indices) == length(values) || throw(DimensionMismatch(
        "selectinds expected the same number of indices and values, got $(length(selected_indices)) and $(length(values))",
    ))
    isempty(selected_indices) && return t
    length(unique(selected_indices)) == length(selected_indices) || throw(
        ArgumentError("selectinds selected indices must not contain duplicates, got $selected_indices"),
    )

    tensor_indices = inds(t)
    for (index, value) in zip(selected_indices, values)
        axis = findfirst(==(index), tensor_indices)
        axis === nothing && throw(ArgumentError("selectinds index $index is not attached to tensor indices $tensor_indices"))
        1 <= value <= dim(index) || throw(ArgumentError(
            "selectinds value for index $index must be in 1:$(dim(index)), got $value",
        ))
    end

    scalar_kind = _tensor_scalar_kind(t)
    tn = _tensor_networks_module()
    t_handle = C_NULL
    selected_handles = Ptr{Cvoid}[]
    result_handle = C_NULL
    try
        t_handle = tn._new_tensor_handle(t, scalar_kind)
        for index in selected_indices
            push!(selected_handles, tn._new_index_handle(index))
        end
        positions = Csize_t.(values .- 1)

        out = Ref{Ptr{Cvoid}}(C_NULL)
        status = ccall(
            tn._t4a(:t4a_tensor_select_indices),
            Cint,
            (Ptr{Cvoid}, Csize_t, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}, Ref{Ptr{Cvoid}}),
            t_handle,
            Csize_t(length(selected_handles)),
            selected_handles,
            positions,
            out,
        )
        tn._check_backend_status(status, "selecting tensor indices")
        result_handle = out[]
        result = tn._lazy_tensor_from_owned_handle(result_handle)
        result_handle = C_NULL
        return result
    finally
        tn._release_tensor_handle(result_handle)
        for handle in reverse(selected_handles)
            tn._release_index_handle(handle)
        end
        tn._release_tensor_handle(t_handle)
    end
end

function selectinds(t::Tensor, selections::Pair{Index,<:Integer}...)
    return selectinds(t, Index[first(selection) for selection in selections], Int[last(selection) for selection in selections])
end

function _contract_tensor_onehot(t::Tensor, oh::OneHotTensor)
    axis = findfirst(==(oh.index), t.inds)
    axis === nothing && return contract(t, Tensor(oh))
    return selectinds(t, oh.index => oh.value)
end

contract(t::Tensor, oh::OneHotTensor) = _contract_tensor_onehot(t, oh)
contract(oh::OneHotTensor, t::Tensor) = _contract_tensor_onehot(t, oh)
Base.:*(t::Tensor, oh::OneHotTensor) = contract(t, oh)
Base.:*(oh::OneHotTensor, t::Tensor) = contract(oh, t)
