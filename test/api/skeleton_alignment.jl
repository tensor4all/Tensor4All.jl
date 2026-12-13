using Test
using Tensor4all
using QuanticsGrids

@testset "Skeleton API alignment" begin
    @test isdefined(Tensor4all, :TensorNetworks)
    @test isdefined(Tensor4all, :SimpleTT)
    @test isdefined(Tensor4all, :TensorCI)
    @test isdefined(Tensor4all, :QuanticsTransform)
    @test isdefined(Tensor4all, :QuanticsTCI)

    @test !isdefined(Tensor4all, :TreeTensorNetwork)
    @test !isdefined(Tensor4all, :MPS)
    @test !isdefined(Tensor4all, :MPO)
    @test !isdefined(Tensor4all, :affine_transform)
    @test !isdefined(Tensor4all, :shift_transform)

    @test isdefined(Tensor4all, :QuanticsGrids)
    @test Tensor4all.QuanticsGrids.DiscretizedGrid === QuanticsGrids.DiscretizedGrid

    @test isdefined(Tensor4all.TensorNetworks, :TensorTrain)
    @test isdefined(Tensor4all.TensorNetworks, :LinearOperator)
    @test isdefined(Tensor4all.TensorNetworks, :apply)
    @test !isdefined(Tensor4all.QuanticsTransform, :LinearOperator)
end

@testset "Module and constant docstrings (#110)" begin
    for (mod, sym) in (
        (Tensor4all, :SKELETON_PHASE),
        (Tensor4all.TensorNetworks, :linkinds),
        (Tensor4all.TensorNetworks, :TensorNetworks),
        (Tensor4all.ITensorCompat, :ITensorCompat),
        (Tensor4all.SimpleTT, :SimpleTT),
        (Tensor4all.TensorCI, :TensorCI),
        (Tensor4all.QuanticsGrids, :QuanticsGrids),
        (Tensor4all.QuanticsTCI, :QuanticsTCI),
        (Tensor4all.QuanticsTransform, :QuanticsTransform),
        (Tensor4all.InterpolativeQTT, :InterpolativeQTT),
    )
        @test haskey(Base.Docs.meta(mod), Base.Docs.Binding(mod, sym))
    end
end
