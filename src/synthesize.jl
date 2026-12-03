using Interpolations: linear_interpolation
import .ContinuumAbsorption: total_continuum_absorption, continuum_absorption_and_scattering
using .RadiativeTransfer

"""
    SynthesisResult

The result of a synthesis. Returned by [`synthesize`](@ref).

# Fields

  - `flux`: the output spectrum, in units of erg/s/cm^4/Å
  - `cntm`: the continuum at each wavelength, in the same units as `flux`. This is the same as the
    spectrum obtained with an empty linelist and with H lines turned off.
  - `intensity`: the intensity at each wavelength and mu value, and possibly each layer in the model
    atmosphere, depending on the radiative transfer scheme.
  - `alpha`: the linear absorption coefficient at each wavelength and atmospheric layer, a Matrix of
    size (layers × wavelengths)
  - `nlte_emissivity_deviation`: `nothing` unless the synthesis used departure coefficients, in
    which case it is `Σᵢ κᵢ(rᵢ − 1)` (same shape as `alpha`), the quantity by which the line source
    function departed from `B_ν`.  The source function actually used was
    `B_ν·(1 + nlte_emissivity_deviation/alpha)`.
  - `mu_grid`: a vector of tuples containing the μ values and weights used in the radiative transfer
    calculation. Can be controlled with the `mu_values` keyword argument.
  - `number_densities`: A dictionary mapping `Species` to vectors of number densities at each
    atmospheric layer
  - `electron_number_density`: the electron number density at each atmospheric layer
  - `wavelengths`: The vector of vacuum wavelengths (in Å) over which the synthesis was performed.
    If `air_wavelengths=true` this will not be the same as the input wavelengths.
  - `scattering`: `nothing` unless `coherent_scattering` was on, in which case a `NamedTuple`
    describing the scattering source-function solve: `iterations`, `estimated_error`,
    `unaccelerated` (continuum wavelengths finished without Ng acceleration) and `max_albedo`.
  - `subspectra`: A vector of ranges which can be used to index into `flux` to extract the spectrum
    for each range provided in `wavelength_ranges`.  If you use the standard `λ_start`, `λ_stop`,
    `λ_step` arguments, this will be a vector containing only one range.
"""
@kwdef struct SynthesisResult
    # specify container types to make debugging easier, but more precise typing would be better
    flux::Vector
    cntm::Union{Vector,Nothing}
    intensity::Array # can be either matrix or 3-tensor
    alpha::Matrix
    nlte_emissivity_deviation::Union{Matrix,Nothing} = nothing
    mu_grid::Vector{Tuple}
    number_densities::Dict{Species,Vector}
    electron_number_density::Vector
    wavelengths::Vector
    subspectra::Vector
    scattering::Union{NamedTuple,Nothing} = nothing
end

"""
    synthesize(atm, linelist, A_X, (λ_start, λ_stop); kwargs... )

Compute a synthetic spectrum. Returns a [`SynthesisResult`](@ref).

# Arguments

  - `atm`: the model atmosphere (see [`interpolate_marcs`](@ref) and [`read_model_atmosphere`](@ref))
  - `linelist`: A vector of [`Line`](@ref)s (see [`read_linelist`](@ref),
    [`get_APOGEE_DR17_linelist`](@ref), [`get_GES_linelist`](@ref),
    [`get_GALAH_DR3_linelist`](@ref), and [`get_VALD_solar_linelist`](@ref)).
  - `A_X`: a vector containing the A(X) abundances (log(X/H) + 12) for elements from hydrogen to
    uranium.  [`format_A_X`](@ref) can be used to easily create this vector.
  - The wavelengths at which to synthesize the spectrum.  They can be specified as a
    pair `(λstart, λstop)`, a list of pairs `[(λstart1, λstop1), (λstart2, λstop2), ...]`, or
    as any other valid arguments [described here](@ref wldocs). The default
    spacing is 0.01 Å (and may change between versions), but see
    [the wavelength docs](@ref wldocs) for details, including how to override.

# Example

To synthesize a spectrum between 5000 Å and 5100 Å, with all metal abundances set to
0.5 dex less than the solar value except carbon, which we set to [C/H]=-0.25:

```
linelist = Korg.read_linelist("path/to/linelist.vald")
A_X = format_A_X(-0.5, Dict("C" => -0.25))
atm = Korg.interpolate_marcs(5777, 4.44, A_X)
result = synthesize(atm, linelist, A_X, (5000, 5100))
```

# Optional arguments:

  - `vmic` (default: 1): the microturbulent velocity, ``\\xi``, in km/s. This can be either a scalar
    value or a vector of values, one for each atmospheric layer.
  - `line_buffer` (default: 10): the farthest distance (in Å) any line can be from the provided wavelength range
    before it is discarded. If the edge of your window is near a strong line, you may have to turn
    this up.
  - `cntm_step` (default: 1): the distance (in Å) between points at which the continuum opacity is
    calculated.
  - `hydrogen_lines` (default: `true`): whether or not to include H lines in the synthesis.
  - `use_MHD_for_hydrogen_lines`: whether or not to use the MHD occupation
    probability formalism for hydrogen lines. (MHD is always used for hydrogen bound-free absorption.)
    This is false by default when your last wavelength is > 13,000 Å, true otherwise (discussed in
    [Wheeler+ 2024](https://ui.adsabs.harvard.edu/abs/2023arXiv231019823W/abstract)).
  - `MHD_method` (default: `:hummer_mihalas`): which occupation-probability ("MHD") formalism to use
    for hydrogen level dissolution, both in the bound-free continuum and (when
    `use_MHD_for_hydrogen_lines` is true) in the hydrogen lines.  Options:

      + `:hummer_mihalas` — Hummer & Mihalas 1988 eq. 4.71, Korg's usual treatment.  Its
        neutral-perturber term dominates at cool-star densities.
      + `:synthe` — the Holtsmark-microfield treatment used by ATLAS12/SYNTHE, which counts only
        the ion microfield and has no neutral-perturber term.  **The sign of its effect reverses
        with Teff:** in FGK atmospheres it dissolves *less* than the default (sharper Balmer break,
        more flux red of it), while in A-type atmospheres, where hydrogen is ionized and nₑ is
        high, it dissolves *more* (smeared break, ~30% less flux at 3800 Å). Use this when
        comparing against SYNTHE, but check the direction at your Teff.
      + `:none` — no level dissolution (`w = 1` everywhere).

    See [`Korg.mhd_occupation_w`](@ref) for details and caveats.
  - `hydrogen_line_window_size` (default: 150): the maximum distance (in Å) from each hydrogen line
    center at which to calculate its contribution to the total absorption coefficient.
  - `mu_values` (default: 20): the number of μ values at which to calculate the surface flux, or a
    vector of the specific values to use when doing transfer in spherical geometry. If `mu_points` is
    an integer, the values are chosen per Gauss-Legendre integration. If they are specified directly,
    the trapezoid rule is used for the astrophysical flux. The default value is sufficient for
    accuracy at the 10^-3 level. Note that if you are using the default radiative transfer scheme
    with a plane-parallel model atmosphere, the integral over μ is exact, so this parameter has no
    effect. The points and weights are returned in the `mu_grid` field of the output.
  - `line_cutoff_threshold` (default: `3e-4`): the fraction of the continuum absorption coefficient
    at which line profiles are truncated. This has major performance impacts, since line absorption
    calculations dominate most syntheses. Turn it down for more precision at the expense of runtime.
    The default value should affect final spectra at by a factor of 10^-3 or less compared to no cutoff.
  - `electron_number_density_warn_threshold` (default: `Inf`): if the relative difference between the
    calculated electron number density and the input electron number density is greater than this value,
    a warning is printed. By default, this warning is suppressed (threshold is `Inf`) because it is
    very easily raised in cases where it is of no observable consequence.
    See also `electron_number_density_warn_min_value`, below.
  - `electron_number_density_warn_min_value` (default: `1e-4`): The minimum value of the ratio of
    the electron number density to the total number density at which a warning is printed.
  - `return_cntm` (default: `true`): whether or not to return the continuum at each wavelength.  If
    this is false, `solution.cntm` will be `nothing`.
  - `use_internal_reference_linelist` (default: `true`): whether or not to use the internal linelist
    for computing the opacity at the reference wavelength, which is used for radiative transfer when
    `tau_scheme` is "anchored". If this is false, `linelist` will be used instead if it overlaps with
    the reference wavelength (5000 Å for MARCS model atmospheres). This does not apply when Korg
    does not have a built-in reference linelist for the reference wavelength.
  - `ionization_energies`, a `Dict` mapping `Species` to their first three ionization energies,
    defaults to `Korg.ionization_energies`.
  - `partition_funcs`: a `Dict` mapping `Species` to partition functions (as functions of ln(T)).
    Defaults to data from Barklem & Collet 2016, `Korg.default_partition_funcs`.
  - `equilibrium_constants`: a `Dict` mapping `Species` representing diatomic molecules to the base-10
    log of their molecular equilibrium constants in partial pressure form. Defaults to data from
    Barklem and Collet 2016, `Korg.default_log_equilibrium_constants`.
  - `use_chemical_equilibrium_from` (default: `nothing`): Takes another solution returned by
    `synthesize`. When provided, the chemical equilibrium solution will be taken from this object,
    rather than being recomputed. This is physically self-consistent only when the abundances, `A_X`,
    and model atmosphere, `atm`, are unchanged.
  - `molecular_cross_sections` (default: `[]`): A vector of precomputed molecular cross-sections. See
    [`MolecularCrossSection`](@ref) for how to generate these. If you are using the default radiative
    transfer scheme and set `use_internal_reference_linelist=false`, your molecular cross-sections
    should cover the reference wavelength only if your linelist does.
  - `tau_scheme` (default: "linear"): how to compute the optical depth.  Options are "linear" and
    "bezier" (testing only--not recommended).
  - `I_scheme` (default: `"linear_flux_only"`): how to compute the intensity.  Options are `"linear"`,
    `"linear_flux_only"`, and `"bezier"`.  `"linear_flux_only"` is the fastest, but does not return the
    intensity values anywhere except at the top of the atmosphere.  "linear" performs an equivalent
    calculation, but stores the intensity at every layer. `"bezier"` is for testing and not
    recommended.
  - `isotopic_abundances` (default: `nothing`): a dictionary mapping isotopes to their
    abundances.  This is used to calculate the isotopic abundance of each element in the linelist.
    The default value is nothing meaning the linelist is not corrected for isotopic abundances.
  - `fix_electron_density_to_atmosphere` (default: `false`): if `true`, the electron density is fixed to
    the value given in the model atmosphere, rather than being calculated from the chemical equilibrium
    solution. This is not physically self-consistent, but can be useful for testing the sensitivity of
    the spectrum to the electron density.
  - `coherent_scattering` (default: `false`): if `true`, treat continuum scattering (electron/Thomson +
    Rayleigh) as *coherent scattering* in the radiative transfer, solving the source function
    `S = (1-a)B + a·J` (albedo `a = α_scat/α_total`) by accelerated Λ-iteration, rather than lumping
    scattering into the extinction with `S = B` (thermal absorption).  This brightens the emergent flux
    where the scattering albedo is large (the metal-poor near-UV).  The scattering source function is
    solved on the continuum grid and its mean intensity `J` interpolated onto the synthesis grid; line
    opacity dilutes the albedo (so scattering vanishes in line cores).  Currently supported only for
    planar atmospheres with the "anchored" τ scheme.
  - `nlte` (default: `nothing`): departure coefficients for selected lines, which make those lines'
    opacity and source function non-LTE.  Either a [`Korg.NLTE`](@ref) (built with
    [`Korg.nlte_departures`](@ref), or from coefficients you supply yourself), or a `NamedTuple` of
    keyword arguments for `nlte_departures` — at minimum `(; Teff, logg)`, since those are grid
    axes that cannot be recovered from the atmosphere.  `nothing` is plain LTE.

    Tagged lines get opacity `κ_LTE·b_l[1 − (b_u/b_l)e^−x]/[1 − e^−x]` and source function
    `(2hν³/c²)/[(b_l/b_u)e^x − 1]`, both exact rather than Wien-limit.  Their product is
    `b_u·κ_LTE·B_ν`, so the emergent source function is `B_ν(α + Σᵢκᵢ(rᵢ−1))/α` with the sum running
    only over the tagged lines — every LTE line and the continuum drop out of it identically.  See
    `src/nlte.jl`.

    Building the coefficients costs about a millisecond, so passing the `NamedTuple` form inside a
    likelihood is fine; but if the atmosphere and abundances are fixed across calls, build the
    `Korg.NLTE` once with [`Korg.nlte_departures`](@ref) and pass that instead.
  - `nlte_grid_dir` (default: `nothing`): where the `.nlte` runtime grid files live, overriding
    `\$KORG_NLTE_DIR`.  Only meaningful with the `NamedTuple` form of `nlte` (an already-built
    `Korg.NLTE` has nothing left to read).  Per-element `\$NLTE_GRID_*` variables still win over
    both.
"""
function synthesize(atm::ModelAtmosphere, linelist, A_X::AbstractVector{<:Real},
                    wavelength_params...;
                    vmic=1.0,
                    line_buffer::Real=10.0,
                    cntm_step::Real=1.0,
                    hydrogen_lines=true,
                    use_MHD_for_hydrogen_lines::Union{Nothing,Bool}=nothing,
                    MHD_method::Symbol=:hummer_mihalas,
                    hydrogen_line_window_size=150,
                    mu_values=20,
                    line_cutoff_threshold=3e-4,
                    electron_number_density_warn_threshold=Inf,
                    electron_number_density_warn_min_value=1e-4,
                    return_cntm=true,
                    use_internal_reference_linelist=true,
                    I_scheme="linear_flux_only",
                    tau_scheme="anchored",
                    ionization_energies=ionization_energies,
                    partition_funcs=default_partition_funcs,
                    log_equilibrium_constants=default_log_equilibrium_constants,
                    molecular_cross_sections=[],
                    isotopic_abundances=nothing,
                    use_chemical_equilibrium_from=nothing,
                    fix_electron_density_to_atmosphere=false,
                    coherent_scattering=false,
                    nlte=nothing,
                    nlte_grid_dir=nothing,
                    )::SynthesisResult
    wls = if length(wavelength_params) > 1
        @warn "Passing multiple wavelength parameters to `synthesize` is deprecated.  Package them in a tuple instead: synthesize(atm, linelist, A_X, (λ_start, λ_stop))"
        Wavelengths(wavelength_params)
    else
        Wavelengths(wavelength_params[1])
    end

    if isnothing(use_MHD_for_hydrogen_lines)
        use_MHD_for_hydrogen_lines = wls[end] < 13_000 * 1e-8
    end

    if !(MHD_method in (:hummer_mihalas, :synthe, :none))
        throw(ArgumentError("MHD_method must be :hummer_mihalas, :synthe, or :none, " *
                            "not $MHD_method"))
    end

    if !(isnothing(nlte) || nlte isa NamedTuple || nlte isa NLTE)
        throw(ArgumentError("`nlte` must be a Korg.NLTE, a NamedTuple of nlte_departures " *
                            "keyword arguments, or nothing; got $(typeof(nlte))"))
    end
    if !isnothing(nlte_grid_dir) && nlte isa NLTE
        throw(ArgumentError("`nlte_grid_dir` says where to READ departure coefficients from, but " *
                            "`nlte` is an already-built Korg.NLTE, so nothing will be read.  Pass " *
                            "`nlte_grid_dir` to `nlte_departures` when you build it instead."))
    end

    if coherent_scattering
        (atm isa PlanarAtmosphere) ||
            throw(ArgumentError("coherent_scattering currently supports only planar atmospheres"))
        (tau_scheme == "anchored") ||
            throw(ArgumentError("coherent_scattering currently requires tau_scheme=\"anchored\""))
    end

    # Add wavelength bounds check (Rayleigh scattering limitation)
    # we should really have an upper bound as well
    min_allowed_wavelength = 1300.0 * 1e-8  # cm
    if first(wls) < min_allowed_wavelength
        # this restriction comes from the Rayleigh scattering calculations
        throw(ArgumentError("Requested wavelength range ($(wls)) " *
                            " extends blue-ward of 1300 Å, the lowerest allowed wavelength."))
    end

    # work in cm
    cntm_step *= 1e-8
    line_buffer *= 1e-8

    # wavelengths at which to calculate the continuum
    cntm_windows = map(eachwindow(wls)) do (λstart, λstop)
        (λstart - line_buffer - cntm_step, λstop + line_buffer + cntm_step)
    end
    cntm_windows, _ = merge_bounds(cntm_windows)
    cntm_wls = Wavelengths([w[1]:cntm_step:w[2] for w in cntm_windows])

    #sort the lines if necessary
    if !issorted(linelist; by=l -> l.wl)
        @warn "Linelist isn't sorted. Sorting it, which may cause a significant delay."
        linelist = sort(linelist; by=l -> l.wl)
    end
    # sort linelist and remove lines far from the synthesis region
    # first just the ones needed for α5 (fall back to default if they aren't provided)
    if tau_scheme == "anchored"
        linelist5 = get_reference_wavelength_linelist(linelist, atm.reference_wavelength;
                                                      use_internal_reference_linelist)
    end
    # now the ones for the synthesis
    linelist = filter_linelist(linelist, wls, line_buffer)

    # A NamedTuple is sugar for "build the departure coefficients for me".  Done here, after the
    # linelist has been cut to the window, so that only the grids owning a tagged transition IN THIS
    # WINDOW are opened -- a Na D synthesis needs no Ca file installed.  Returns `nothing`, i.e.
    # plain LTE, when no eligible transition is in the window.
    if nlte isa NamedTuple
        # Default vmic to the synthesis's own (it is a grid axis) and grid_dir to `nlte_grid_dir`,
        # but let anything named in the NamedTuple itself win.
        defaults = isnothing(nlte_grid_dir) ? (; vmic) : (; vmic, grid_dir=nlte_grid_dir)
        nlte = nlte_departures(atm, linelist, A_X; merge(defaults, nlte)...)
    end
    # Which line is which transition.  Computed once here rather than inside the threaded line loop.
    line_nlte_tags = isnothing(nlte) ? nothing : nlte_tags(linelist, nlte.transitions)
    if !isnothing(line_nlte_tags) && !any(>(0), line_nlte_tags)
        nlte = nothing
        line_nlte_tags = nothing
    end

    if length(A_X) != MAX_ATOMIC_NUMBER || (A_X[1] != 12)
        throw(ArgumentError("A(H) must be a 92-element vector with A[1] == 12."))
    end

    abs_abundances = @. 10^(A_X - 12) # n(X) / n_tot
    abs_abundances ./= sum(abs_abundances) #normalize so that sum(n(X)/n_tot) = 1

    # float-like type general to handle dual numbers
    # α_type = promote_type(eltype(atm.layers).parameters..., eltype(linelist).parameters...,
    #                       eltype(wls), typeof(vmic), typeof.(abs_abundances)...)

    # Early error if linelist is empty (will cause indexing errors below)
    if isempty(linelist)
      sample_line = Korg.Line(0.0, 0.0, Korg.Species("1.0"), 0.0, 1.0, 0.0, (0.0, 0.0), nothing)
    else
      sample_line = linelist[1]
    end

    sample_layer = atm.layers[begin]
    # sample_line = linelist[begin]

    alpha_ref_eltype = if (tau_scheme == "anchored") && hasproperty(atm, :alpha_ref) && (atm.alpha_ref !== nothing)
        eltype(atm.alpha_ref)
    else
        Float64
    end

    # `vmic` is either a scalar or one value per layer; `promote_type` must see the *number* type
    # either way.  Passing `typeof(vmic)` for a per-layer vector promotes to Any and trips the
    # assertion below.
    vmic_eltype = vmic isa Number ? typeof(vmic) : eltype(vmic)

    α_type = promote_type(
        typeof(sample_layer.tau_ref),
        typeof(sample_layer.z),
        typeof(sample_layer.temp),
        typeof(sample_layer.electron_number_density),
        typeof(sample_line.wl),
        typeof(sample_line.log_gf),
        typeof(sample_line.E_lower),
        typeof(sample_line.gamma_rad),
        typeof(sample_line.gamma_stark),
        typeof(sample_line.vdW[1]),
        typeof(sample_line.vdW[2]),
        eltype(wls),
        vmic_eltype,
        eltype(abs_abundances),
        alpha_ref_eltype,
        isnothing(nlte) ? Float64 : eltype(nlte.b_lower),
    )
    @assert α_type != Any "α_type inferred as Any — likely due to malformed linelist or atmosphere."


    #the absorption coefficient, α, for each wavelength and atmospheric layer
    α = Matrix{α_type}(undef, length(atm.layers), length(wls))
    # The NLTE emissivity deviation, Σᵢ κᵢ(rᵢ − 1) with rᵢ = Sᵢ/B_ν, the companion to α.  Only lines
    # with departure coefficients contribute, so it stays identically zero away from them and the
    # LTE line loop never writes to it.  Allocated only when NLTE is on: it is the same size as α.
    nlte_dev = isnothing(nlte) ? nothing : zeros(α_type, size(α))
    # each layer's absorption at reference λ. This isn't used with the "anchored" τ scheme.
    # α_ref = Vector{α_type}(undef, length(atm.layers))
    α_ref = (tau_scheme == "anchored") ? Vector{α_type}(undef, length(atm.layers)) : nothing

    use_external_alpha_ref = (tau_scheme == "anchored") &&
                            hasproperty(atm, :alpha_ref) &&
                            (getproperty(atm, :alpha_ref) !== nothing)

    if use_external_alpha_ref
        # sanity
        length(atm.alpha_ref) == length(atm.layers) ||
            throw(ArgumentError("atm.alpha_ref length must match number of atmosphere layers"))
    end

    triples = map(enumerate(atm.layers)) do (i, layer)
        nₑ, n_dict = if isnothing(use_chemical_equilibrium_from)
            chemical_equilibrium(layer.temp, layer.number_density,
                                 layer.electron_number_density,
                                 abs_abundances, ionization_energies,
                                 partition_funcs, log_equilibrium_constants;
                                 electron_number_density_warn_threshold=electron_number_density_warn_threshold,
                                 electron_number_density_warn_min_value=electron_number_density_warn_min_value)
        else
            let sol = use_chemical_equilibrium_from
                (sol.electron_number_density[i],
                 Dict(s => sol.number_densities[s][i] for s in keys(sol.number_densities)))
            end
        end
        if fix_electron_density_to_atmosphere
            # SYNTHE-like: hold nₑ at the model-atmosphere value and repartition each
            # element's ionization via Saha at that fixed nₑ (conserving the element's
            # atomic total).  This makes Korg use the atmosphere's converged electron
            # density everywhere -- continuum (incl. H⁻) and line opacity -- as SYNTHE does.
            # (Molecular densities are left at their chem-eq values; negligible for the
            # atomic-ionization test.)
            ne_atm = layer.electron_number_density
            for Z in 1:MAX_ATOMIC_NUMBER
                sI   = Species(Formula(Z), 0)
                sII  = Species(Formula(Z), 1)
                sIII = Species(Formula(Z), 2)
                ntot = n_dict[sI] + n_dict[sII] + n_dict[sIII]
                wII, wIII = saha_ion_weights(layer.temp, ne_atm, Z, ionization_energies,
                                             partition_funcs)
                denom = 1 + wII + wIII
                n_dict[sI]   = ntot / denom
                n_dict[sII]  = wII  * ntot / denom
                n_dict[sIII] = wIII * ntot / denom
            end
            n_dict[species"H-"] = Hminus_nK(layer.temp) * n_dict[species"H I"] * ne_atm
            nₑ = ne_atm
        end

        if isfinite(nₑ) && layer.electron_number_density > 0
            r = nₑ / layer.electron_number_density
            if r > 2.0 || r < 0.5   # pick whatever threshold you want
                @warn "CE ne mismatch" i=i T=layer.temp ne_calc=nₑ ne_atm=layer.electron_number_density ratio=r
            end
        end

        if !fix_electron_density_to_atmosphere
            ne_atm = layer.electron_number_density
            ne_ce  = nₑ
            if isfinite(ne_atm) && ne_atm > 0
                r = ne_ce / ne_atm
                if (r < 0.5) || (r > 2.0)
                    @warn "CE nₑ differs strongly from atmosphere" i=i T=layer.temp ne_ce=ne_ce ne_atm=ne_atm ratio=r
                end
            end
        end

        # continuum opacity on the continuum grid.  When coherent_scattering is on we keep the
        # scattering coefficient separate (needed for the source-function solve); otherwise we use
        # the summed total exactly as before (α_cntm_abs_vals / α_cntm_scat_vals stay `nothing`).
        local α_cntm_abs_vals, α_cntm_scat_vals
        if coherent_scattering
            α_cntm_abs_vals, α_cntm_scat_vals = continuum_absorption_and_scattering(
                eachfreq(cntm_wls), layer.temp, nₑ, n_dict, partition_funcs;
                MHD_method=MHD_method)
            α_cntm_abs_vals = reverse(α_cntm_abs_vals)
            α_cntm_scat_vals = reverse(α_cntm_scat_vals)
            α_cntm_vals = α_cntm_abs_vals .+ α_cntm_scat_vals
        else
            α_cntm_abs_vals = nothing
            α_cntm_scat_vals = nothing
            α_cntm_vals = reverse(total_continuum_absorption(eachfreq(cntm_wls), layer.temp, nₑ,
                                                             n_dict, partition_funcs;
                                                             MHD_method=MHD_method))
        end
        α_cntm_layer = linear_interpolation(cntm_wls, α_cntm_vals)
        α[i, :] .= α_cntm_layer(wls)

        if tau_scheme == "anchored"
            if use_external_alpha_ref
                # use provided α_ref (e.g. Rosseland) instead of monochromatic νref
                α_ref[i] = atm.alpha_ref[i]  # no convert; preserves Dual
            else
                α_ref[i] = total_continuum_absorption([c_cgs / atm.reference_wavelength],
                                                      layer.temp, nₑ, n_dict, partition_funcs;
                                                      MHD_method=MHD_method)[1]
            end
        end

        nₑ, n_dict, α_cntm_layer, α_cntm_abs_vals, α_cntm_scat_vals
    end
    nₑs = first.(triples)
    #put number densities in a dict of vectors, rather than a vector of dicts.
    n_dicts = getindex.(triples, 2)
    number_densities = Dict([spec => [n[spec] for n in n_dicts]
                             for spec in keys(n_dicts[1])
                             if spec != species"H III"])
    #vector of continuum-absorption interpolators
    α_cntm = getindex.(triples, 3)

    # coherent-scattering source-function solve (continuum grid), if requested.  We solve
    # S = (1-a)B + a·J on the coarse continuum grid and interpolate J and α_scat onto the fine
    # synthesis grid; the per-wavelength source function is assembled just before each RT call so the
    # albedo can be diluted by line opacity (see `scattering_source` below).
    α_scat_fine = nothing
    J_fine = nothing
    scattering = nothing
    if coherent_scattering
        α_cntm_abs_grid = permutedims(reduce(hcat, getindex.(triples, 4)))   # layers × n_cntm
        α_cntm_scat_grid = permutedims(reduce(hcat, getindex.(triples, 5)))
        B_cntm = blackbody.((l -> l.temp).(atm.layers), cntm_wls')           # layers × n_cntm
        scat_sol = RadiativeTransfer.solve_scattering_source_function(atm, α_cntm_abs_grid,
                                                                      α_cntm_scat_grid, B_cntm,
                                                                      mu_values; α_ref=α_ref)
        J_cntm = scat_sol.mean_intensity
        scattering = (; iterations=scat_sol.iterations,
                      estimated_error=scat_sol.estimated_error,
                      unaccelerated=scat_sol.unaccelerated,
                      max_albedo=maximum(scat_sol.albedo))
        # interpolate the (smooth, continuum-dominated) J and α_scat onto the synthesis grid
        α_scat_fine = similar(α)
        J_fine = similar(α)
        for i in 1:length(atm.layers)
            α_scat_fine[i, :] .= linear_interpolation(cntm_wls, α_cntm_scat_grid[i, :])(wls)
            J_fine[i, :] .= linear_interpolation(cntm_wls, J_cntm[i, :])(wls)
        end
    end
    # blend the thermal (Planck) source with the scattered mean intensity: S = (1-a)B + a·J, with
    # albedo a = α_scat / α_total evaluated at the α passed in (continuum-only or continuum+lines).
    scattering_source(α_total, B) = @. (1 - α_scat_fine / α_total) * B + (α_scat_fine / α_total) * J_fine

    # line contributions to α5
    if tau_scheme == "anchored" && !use_external_alpha_ref
        α_cntm_ref = [_ -> a for a in copy(α_ref)] # lambda per layer

        if isotopic_abundances != nothing
          linelist5_adjusted = map(linelist5) do line
            adjusted_loggf = adjust_loggf_for_isotopes(line, isotopic_abundances)
            Line(line.wl, adjusted_loggf, line.species, line.E_lower,
            line.gamma_rad, line.gamma_stark, line.vdW, line.isotopes)
          end
        else
          linelist5_adjusted = linelist5
        end

        line_absorption!(view(α_ref, :, 1), linelist5_adjusted, Korg.Wavelengths([atm.reference_wavelength * 1e8]), get_temps(atm), nₑs,
                         number_densities,
                         partition_funcs,
                         vmic * 1e5,
                         α_cntm_ref;
                         cutoff_threshold=line_cutoff_threshold)
        interpolate_molecular_cross_sections!(view(α_ref, :, 1),
                                              molecular_cross_sections,
                                              Korg.Wavelengths([atm.reference_wavelength * 1e8]),
                                              get_temps(atm),
                                              vmic,
                                              number_densities)
    end

    source_fn = blackbody.((l -> l.temp).(atm.layers), wls')
    cntm = nothing
    if return_cntm
        # α here is continuum-only (lines are added below), so the scattering albedo is undiluted
        cntm_source = coherent_scattering ? scattering_source(α, source_fn) : source_fn
        cntm, _, _, _ = RadiativeTransfer.radiative_transfer(atm, α, cntm_source, mu_values;
                                                             α_ref=α_ref,
                                                             I_scheme=I_scheme, τ_scheme=tau_scheme)
    end

    if hydrogen_lines
        for (i, (layer, n_dict, nₑ)) in enumerate(zip(atm.layers, n_dicts, nₑs))
            nH_I = n_dict[species"H_I"]
            nHe_I = n_dict[species"He_I"]
            U_H_I = partition_funcs[species"H_I"](log(layer.temp))
            ξ = (isa(vmic, Number) ? vmic : vmic[i]) * 1e5
            hydrogen_line_absorption!(view(α, i, :), wls, layer.temp, nₑ, nH_I, nHe_I,
                                      U_H_I, ξ, hydrogen_line_window_size * 1e-8;
                                      use_MHD=use_MHD_for_hydrogen_lines,
                                      MHD_method=MHD_method)
        end
    end

    if isotopic_abundances != nothing
      linelist_adjusted = map(linelist) do line
        adjusted_loggf = adjust_loggf_for_isotopes(line, isotopic_abundances)
        # preserve the original line but update the log_gf field
        Line(line.wl, adjusted_loggf, line.species, line.E_lower,
             line.gamma_rad, line.gamma_stark, line.vdW, line.isotopes)
      end
    else
      linelist_adjusted = linelist
    end

    line_absorption!(α, linelist_adjusted, wls, get_temps(atm), nₑs, number_densities, partition_funcs,
                     vmic * 1e5, α_cntm; cutoff_threshold=line_cutoff_threshold,
                     nlte_tags=line_nlte_tags,
                     b_lower=isnothing(nlte) ? nothing : nlte.b_lower,
                     b_upper=isnothing(nlte) ? nothing : nlte.b_upper,
                     dev=nlte_dev)
    interpolate_molecular_cross_sections!(α, molecular_cross_sections, wls, get_temps(atm), vmic,
                                          number_densities)

    # α now includes line opacity, so scattering_source dilutes the albedo in line cores
    full_source = coherent_scattering ? scattering_source(α, source_fn) : source_fn
    # The NLTE line source function, as an additive correction so that the LTE expression above is
    # left textually untouched (mathematically folding a factor of 1 into it is a no-op, but it is
    # not a codegen no-op, and leaving it alone is what keeps an LTE run bit-identical).
    # Emissivity η = α_abs·B + B·dev + α_scat·J, so S = η/α = [(1−a)B + aJ] + B·dev/α: the
    # correction is the same with or without coherent scattering.  The stimulated-emission factor is
    # common to `dev` and α and cancels, so this is formed from the raw accumulators.
    if !isnothing(nlte)
        full_source = full_source .+ source_fn .* ifelse.(α .> 0, nlte_dev ./ α, zero(α_type))
    end
    flux, intensity, μ_grid, μ_weights = RadiativeTransfer.radiative_transfer(atm, α, full_source,
                                                                              mu_values;
                                                                              α_ref, I_scheme,
                                                                              τ_scheme=tau_scheme)
    # convert from erg/s/cm^5 to erg/s/cm^4/Å.
    flux .*= 1e-8
    if !isnothing(cntm)
        cntm .*= 1e-8
    end

    SynthesisResult(; flux, cntm, intensity, alpha=α, nlte_emissivity_deviation=nlte_dev,
                    mu_grid=collect(zip(μ_grid, μ_weights)), number_densities,
                    electron_number_density=nₑs, wavelengths=vcat(wls.wl_ranges_Å...),
                    subspectra=subspectrum_indices(wls), scattering)
end

"""
    filter_linelist(linelist, wls, line_buffer)

Return a new linelist containing only lines within the provided wavelength ranges.
"""
function filter_linelist(linelist, wls, line_buffer; warn_empty=true)
    nlines_before = length(linelist)

    last_line_index = 0 # we need to keep track of this across iterations to avoid double-counting lines.
    sub_ranges = map(eachwindow(wls)) do (λstart, λstop)
        first_line_index = searchsortedfirst(linelist, (; wl=λstart - line_buffer); by=l -> l.wl)
        # ensure we don't double-count lines.
        first_line_index = max(first_line_index, last_line_index + 1)

        last_line_index = searchsortedlast(linelist, (; wl=λstop + line_buffer); by=l -> l.wl)

        first_line_index:last_line_index
    end
    linelist = vcat((linelist[r] for r in sub_ranges)...)

    if nlines_before != 0 && length(linelist) == 0 && warn_empty
        @warn "The provided linelist was not empty, but none of the lines were within the provided wavelength range."
    end
    linelist
end

"""
    get_reference_wavelength_linelist(linelist, reference_wavelength)

Arguments:

  - `linelist`: the user-specified linelist.
  - `reference_wavelength`: the reference wavelength of the model atmosphere.

Return a linelist which can be used to calculate the absorption at `reference_wavelength`, which is
required for the standard radiative transfer scheme.  If the provided linelist doesn't contain lines
near `reference_wavelength`, use a built-in one. (see [`_load_alpha_5000_linelist`](@ref))

At present the only built-in fallback is for 5000 Å, which is what MARCS uses. For all other
reference wavelengths, the user-provided linelist must contain lines near the reference wavelength.
"""
function get_reference_wavelength_linelist(linelist, reference_wavelength;
                                           use_internal_reference_linelist)
    if reference_wavelength == 5e-5 && use_internal_reference_linelist
        return _alpha_5000_default_linelist
    end

    # start by getting the lines in the provided linelist which effect the synthesis at 5000 Å
    # use a 21 Å line buffer, which 1 Å bigger than the coverage of the fallback linelist.
    filtered_linelist = filter_linelist(linelist, Korg.Wavelengths((5000, 5000)), 21e-8;
                                        warn_empty=false)

    # handle non-5000 Å reference wavelengths. There's no built-in fallback for these.
    if reference_wavelength != 5e-5
        if length(filtered_linelist) == 0
            throw(ArgumentError("The provided linelist does not contain any lines near the reference wavelength of $reference_wavelength Å. Korg has an internal reference linelist for 5000 Å (the MARCS default), but not for other values."))
        else
            filtered_linelist
        end
    end

    # if there aren't any, use the built-in one
    if length(filtered_linelist) == 0
        _alpha_5000_default_linelist
        # if there are some, but they don't actually cross over 5000 Å, use the built-in one where they
        # aren't present
    elseif filtered_linelist[1].wl > 5e-5
        ll = filter(_alpha_5000_default_linelist) do line
            line.wl < filtered_linelist[1].wl
        end
        [ll; filtered_linelist]
    elseif filtered_linelist[end].wl < 5e-5
        ll = filter(_alpha_5000_default_linelist) do line
            line.wl > filtered_linelist[end].wl
        end
        [filtered_linelist; ll]
    else # if the built-in lines span 5000 Å, use them
        filtered_linelist
    end
end

"""
    blackbody(T, λ)

The value of the Planck blackbody function for temperature `T` at wavelength `λ` [cm].
"""
function blackbody(T, λ)
    h = hplanck_cgs
    c = c_cgs
    k = kboltz_cgs

    2 * h * c^2 / λ^5 * 1 / expm1(h * c / λ / k / T)
end

"""
    adjust_loggf_for_isotopes(line::Line, iso_abundances::Dict{Int, Dict{Int, Float64}})

Return the log(gf) value of `line`, adjusted for the isotopic abundances provided in `iso_abundances`.

This works for:
  - atomic lines, where `line.isotopes` is an `Int` (e.g., 12 for C-12),
  - molecular lines, where `line.isotopes` is a `Vector{Int}` (e.g., [12, 13]),
  - or `nothing` (in which case `line.log_gf` is returned unmodified).
"""
function adjust_loggf_for_isotopes(line::Line, iso_abundances::Dict{Int, Dict{Int, Float64}})
    if line.isotopes === nothing
        return line.log_gf
    end

    # --- atomic case ---
    if isa(line.isotopes, Int)
        Z = Int.(Korg.get_atoms(line.species.formula)[1])
        A = line.isotopes
        if haskey(iso_abundances, Z) && haskey(iso_abundances[Z], A)
          X = iso_abundances[Z][A]
          return line.log_gf + log10(X)
        else
          return line.log_gf
        end
    end

    # --- molecular case ---
    if isa(line.isotopes, AbstractVector{<:Int})
        atoms = Int.(Korg.get_atoms(line.species.formula))
        if length(atoms) != length(line.isotopes)
            @warn "Mismatch in number of atoms and isotopes for $(line.species). Returning unmodified log_gf"
            return line.log_gf
        end

        log_corr = 0.0
        for (Z, A) in zip(atoms, line.isotopes)
          if haskey(iso_abundances, Z) && haskey(iso_abundances[Z], A)
            log_corr += log10(iso_abundances[Z][A])
          else
            log_corr += 0.0 # no correction because the isotope isn't present in the abundances
          end
        end
        return line.log_gf + log_corr
    end

    # fallback
    return line.log_gf
end