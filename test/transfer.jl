@testset "transfer" begin
    using SpecialFunctions: expint

    @testset "expint" begin
        xs = 2:0.01:8
        @test Korg.RadiativeTransfer.exponential_integral_2.(xs)≈expint.(2, xs) rtol=1e-3
    end

    @testset "compare transfer schemes" begin
        # 3.0 is where we transition from planar to spherical atmospheres in the marcs grid
        atm = interpolate_marcs(5000.0, 3.0)
        patm = Korg.PlanarAtmosphere(atm)

        sol = synthesize(atm, [], format_A_X(), (5000, 5001))
        ref_ind = 1

        wl_cm = sol.wavelengths * 1e-8
        S = Korg.blackbody.(Korg.get_temps(atm), wl_cm')

        for atm in [atm, patm], τ_scheme in ["anchored", "bezier"],
            I_scheme in ["linear", "linear_flux_only", "bezier"],
            include_inward_rays in [true, false]

            flux, _ = Korg.RadiativeTransfer.radiative_transfer(atm, sol.alpha, S, 20;
                                                                include_inward_rays=include_inward_rays,
                                                                α_ref=sol.alpha[:, ref_ind],
                                                                τ_scheme=τ_scheme,
                                                                I_scheme=I_scheme)

            atmtype = if atm isa Korg.PlanarAtmosphere
                "planar"
            else
                "spherical"
            end
            @test assert_allclose_grid(sol.flux, flux * 1e-8,
                                       [("λ [$I_scheme $τ_scheme $atmtype]", sol.wavelengths, "Å")];
                                       rtol=0.16, print_rachet_info=false)
        end
    end

    @testset "scattering source function at high albedo" begin
        # Regression test: with the albedo near 1 the Ng extrapolation moves away from the fixed
        # point again and again.  The solver used to run to its iteration cap and return the
        # unconverged source function (wrong by factors of a few) without a word.  It must now
        # drop the acceleration where it fails, converge, and agree with the plain iteration.
        RT = Korg.RadiativeTransfer
        atm = Korg.read_model_atmosphere("data/sun.mod")
        T = Korg.get_temps(atm)
        α_ref = [l.number_density for l in atm.layers] .* 1e-26
        α_scat = α_ref .* ones(1, 3)
        α_abs = α_scat .* 1e-4                                  # albedo 0.9999 at every depth
        B = Korg.blackbody.(T, [1.9e-5 2.0e-5 2.1e-5])
        fast = RT.solve_scattering_source_function(atm, α_abs, α_scat, B, 20; α_ref=α_ref)
        slow = RT.solve_scattering_source_function(atm, α_abs, α_scat, B, 20; α_ref=α_ref,
                                                   accelerate=false, tol=1e-7, maxiter=100_000)
        @test fast.unaccelerated > 0                            # the case does trip the safeguard
        @test fast.estimated_error < 1e-4
        @test fast.source_function≈slow.source_function rtol=5e-4
        # running out of iterations is an error, not an answer
        @test_throws ErrorException RT.solve_scattering_source_function(atm, α_abs, α_scat, B, 20;
                                                                        α_ref=α_ref, maxiter=20)
    end

    @testset "mu grid" begin
        @testset "valid specifications" for mu_specification in [
            5,
            20,
            [0, 0.2, 1.0],
            0:0.5:1.0,
            [1.0]
        ]
            # what length should it be?
            if mu_specification isa Number
                n = mu_specification
            else
                n = length(mu_specification)
            end

            μs, ws = Korg.RadiativeTransfer.generate_mu_grid(mu_specification)
            @test length(μs) == n
            @test length(ws) == n
            @test sum(ws) ≈ 1.0
        end

        @testset "invalid mu specifications" begin
            @test_throws ArgumentError Korg.RadiativeTransfer.generate_mu_grid(1:-0.5:0)
            @test_throws ArgumentError Korg.RadiativeTransfer.generate_mu_grid(1:0.5:2)
            @test_throws ArgumentError Korg.RadiativeTransfer.generate_mu_grid([-0.5, 0.5])
        end
    end
end
