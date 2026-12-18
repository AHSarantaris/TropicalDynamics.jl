using TropicalDynamics
using CairoMakie
using Test

@testset "TropicalDynamics" begin
    @test example() == "Hello from TropicalDynamics"
end

@testset "TropicalDynamicalSystem" begin
    # Simple 2-monomial-per-polynomial system
    F = [1.0  0.0  0  0;
         2.0  1.0  1  0]
    G = [1.5  0.5  0  1;
         2.5  1.5  1  1]

    TDS = TropicalDynamicalSystem(F, G)

    @test TDS.nU == 2
    @test TDS.nV == 2
    @test TDS.nI == 4
    @test length(TDS.delta) == 4
    @test length(TDS.alpha) == 4
    @test size(TDS.deg) == (4, 2)
    @test size(TDS.flowVectors) == (2, 4)
    @test length(TDS.equalDegreeIndex) == 4
    @test size(TDS.points, 1) == 2
    @test size(TDS.manifoldDirection, 1) == 2

    # Empty polynomial handling
    TDS_emptyF = TropicalDynamicalSystem(zeros(Float64, 0, 4), G)
    @test TDS_emptyF.nU == 0
    @test TDS_emptyF.nV == 2

    # Manifold type constants are defined
    @test TDS_CROSSING == 1
    @test TDS_TRANSVERSAL_NULLCLINE == 4
end

@testset "TropicalPhasePlane" begin
    F = [1.0  0.0  0  0;
         2.0  1.0  1  0]
    G = [1.5  0.5  0  1;
         2.5  1.5  1  1]

    fig = TropicalPhasePlane(F, G, nothing, nothing, false)
    @test fig isa Figure

    fig2 = TropicalPhasePlane(F, G, [-3, 3], [-3, 3], true)
    @test fig2 isa Figure
end
