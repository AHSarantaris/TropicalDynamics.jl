# src/tropical_phase_plane.jl
# Pure-Julia recreation of the MATLAB `TropicalPhasePlane` function using CairoMakie.
#
# Port notes:
#   * Makie replaces MATLAB's plotting primitives:
#       plot/line  -> lines!
#      scatter     -> scatter!
#      text        -> text!
#      arrows      -> arrows!
#      polyfill    -> poly!
#   * The missing MATLAB helpers (`getLimits`, `getPolygonVertices`,
#     `centroid`, `LineArrow`, `FilledArrow`, `plotEquilibrium`, `fontsize`)
#     are reimplemented here.

# using CairoMakie
using GLMakie

# ---------------------------------------------------------------------------
# Styling constants (mirror MATLAB colors)
# ---------------------------------------------------------------------------

const PHASE_COLORS = [
    (0.6, 0.7, 1),     # blue-ish   (d_u > 0)
    (0.8, 0.9, 1),     # light blue (d_u < 0)
    (1.0, 0.6, 0.6),   # red-ish    (d_v > 0)
    (1.0, 0.85, 0.7),  # peach      (d_v < 0)
]

const PHASE_MIXED = [
    (0.9, 0.98, 0.8),  # light green  (-,-)
    (0.95, 0.8, 0.9),  # purple       (-,+)
    (0.6, 0.9, 0.8),   # dark green   (+,-)
    (0.8, 0.7, 0.9),   # violet       (+,+)
]

const PHASE_LINE_COLOR = (0.0, 0.0, 0.0)
const PHASE_MARKER_SIZE = 8
const PHASE_FONT_SIZE = 8

# ---------------------------------------------------------------------------
# Limit helpers
# ---------------------------------------------------------------------------

"""
    _opt_lim(x)

Convert an optional limit (nothing / empty / 2-vector) to a `Vector{Float64}`
of length 2, or `nothing` if not provided.
"""
function _opt_lim(x)
    if isnothing(x) || isempty(x)
        return nothing
    end
    return Float64[x[1], x[2]]
end

"""
    get_limits(points, ulim, vlim, TDS)

Mirror MATLAB `getLimits`.  Returns `(ulim, vlim)` as 2-vectors.
"""
function get_limits(points, ulim, vlim, TDS)
    tol = TDS_TOL
    ulim = _opt_lim(ulim)
    vlim = _opt_lim(vlim)

    if !isempty(points) && size(points, 2) > 0
        u_min, u_max = extrema(points[1, :])
        v_min, v_max = extrema(points[2, :])
        if isnothing(ulim)
            ulim = [u_min, u_max]
        end
        if isnothing(vlim)
            vlim = [v_min, v_max]
        end
    elseif isnothing(ulim) && isnothing(vlim)
        # No points: compute default limits from the monomial data (MATLAB logic)
        diffAlpha = maximum(TDS.alpha) - minimum(TDS.alpha)
        diffDegF = maximum(TDS.deg[:, 1]) - minimum(TDS.deg[:, 1])
        diffDegG = maximum(TDS.deg[:, 2]) - minimum(TDS.deg[:, 2])
        umax = diffDegF == 0 ? 1.0 + diffAlpha : 1.0 + diffAlpha / diffDegF
        vmax = diffDegG == 0 ? 1.0 + diffAlpha : 1.0 + diffAlpha / diffDegG
        mval = max(umax, vmax)
        ulim = mval * [-1.0, 1.0]
        vlim = copy(ulim)
    end

    if isnothing(ulim) && !isnothing(vlim)
        ulim = copy(vlim)
    end
    if isnothing(vlim) && !isnothing(ulim)
        vlim = copy(ulim)
    end

    # Fallback if still nothing
    if isnothing(ulim)
        ulim = [-1.0, 1.0]
    end
    if isnothing(vlim)
        vlim = [-1.0, 1.0]
    end

    # Expand degenerate (zero-width) limits so Makie accepts them
    if ulim[1] == ulim[2]
        ulim = [ulim[1] - 1.0, ulim[2] + 1.0]
    end
    if vlim[1] == vlim[2]
        vlim = [vlim[1] - 1.0, vlim[2] + 1.0]
    end

    return (ulim, vlim)
end

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

"""
    _clip_halfplane(P, a, b)

Clip a convex polygon `P` (2 x n vertices, ordered) by the half-plane
`a · x <= b`.  Returns the clipped polygon (2 x m) or an empty matrix.
"""
function _clip_halfplane(P::Matrix{Float64}, a::Vector{Float64}, b::Float64)
    n = size(P, 2)
    n == 0 && return zeros(2, 0)
    verts = Vector{Vector{Float64}}()
    for i in 1:n
        j = mod(i, n) + 1
        v1 = P[:, i]
        v2 = P[:, j]
        d1 = dot(a, v1) - b
        d2 = dot(a, v2) - b
        in1 = d1 <= TDS_TOL
        in2 = d2 <= TDS_TOL
        if in1
            push!(verts, [v1[1], v1[2]])
        end
        if in1 != in2
            t = d1 / (d1 - d2)
            push!(verts, [v1[1] + t * (v2[1] - v1[1]),
                          v1[2] + t * (v2[2] - v1[2])])
        end
    end
    if isempty(verts)
        return zeros(2, 0)
    end
    return hcat(verts...)
end

"""
    _polygon_centroid(P)

Area centroid of an ordered polygon `P` (2 x n).  Falls back to the mean of
vertices for degenerate input.  Returns a 2-vector.
"""
function _polygon_centroid(P::Matrix{Float64})
    n = size(P, 2)
    if n == 0
        return [0.0, 0.0]
    end
    if n < 3
        return [sum(P[1, :]) / length(P[1, :]), sum(P[2, :]) / length(P[2, :])]
    end
    A2 = 0.0   # 2 * signed area
    cx = 0.0
    cy = 0.0
    for i in 1:n
        j = mod(i, n) + 1
        cross = P[1, i] * P[2, j] - P[1, j] * P[2, i]
        A2 += cross
        cx += (P[1, i] + P[1, j]) * cross
        cy += (P[2, i] + P[2, j]) * cross
    end
    if abs(A2) < 1e-14
        return [sum(P[1, :]) / length(P[1, :]), sum(P[2, :]) / length(P[2, :])]
    end
    return [cx / (3 * A2), cy / (3 * A2)]
end

"""
    get_polygon_vertices(TDS, ulim, vlim)

Compute the region (tropical cell) for each monomial, clipped to the
axis rectangle `[ulim] x [vlim]`.

Returns a NamedTuple with:
- `vertices::Vector{Matrix{Float64}}` : vertices[i] is 2 x nverts for region i
- `linePoints::Matrix{Float64}`     : the tropical points (2 x nP)
- `linePointMap::Array{Int,3}`      : nI x nI x 2 (mirrors pointMap)
"""
function get_polygon_vertices(TDS, ulim, vlim)
    nI = TDS.nI
    vertices = [zeros(2, 0) for _ in 1:nI]
    # Bounding box (ordered CCW): [x1 x2 x2 x1; y1 y1 y2 y2]
    box = [ulim[1] ulim[2] ulim[2] ulim[1];
           vlim[1] vlim[1] vlim[2] vlim[2]]
    for i in 1:nI
        poly = copy(box)
        for k in 1:nI
            k == i && continue
            # Region where monomial i is maximal:
            #   deg[i]·x + alpha[i] >= deg[k]·x + alpha[k]
            # <=> (deg[k]-deg[i])·x <= alpha[i] - alpha[k]
            a = TDS.deg[k, :] .- TDS.deg[i, :]
            b = TDS.alpha[i] - TDS.alpha[k]
            poly = _clip_halfplane(poly, a, b)
            if size(poly, 2) < 3
                break
            end
        end
        vertices[i] = poly
    end
    return (vertices=vertices,
            linePoints=TDS.points,
            linePointMap=TDS.pointMap)
end

# ---------------------------------------------------------------------------
# Tropical curve drawing
# ---------------------------------------------------------------------------

"""
    _tropical_curve!(ax, TDS, ulim, vlim; color, linewidth)

Draw the manifold segments of `TDS` as line segments between consecutive
tropical points that share a manifold.  Rays (single endpoint) are extended
to the plot boundary.
"""
function _tropical_curve!(ax, TDS, ulim, vlim; color=(0.0, 0.0, 0.0), linewidth=2.0)
    nI = TDS.nI
    nP = size(TDS.points, 2)
    nP == 0 && return
    L = 10.0 * max(1.0, abs(ulim[2] - ulim[1]), abs(vlim[2] - vlim[1]))
    for i in 1:nI
        for j in (i + 1):nI
            m = TDS.manifoldMap[i, j]
            m == 0 && continue
            lpm = TDS.pointMap[i, j, :]
            idx = lpm[lpm .!= 0]
            isempty(idx) && continue
            if length(idx) >= 2
                p1 = TDS.points[:, idx[1]]
                p2 = TDS.points[:, idx[2]]
                lines!(ax, [p1[1], p2[1]], [p1[2], p2[2]];
                       color=color, linewidth=linewidth)
            elseif length(idx) == 1
                # Ray (single endpoint): extend along the manifold direction,
                # far enough to cross the plot boundary (Makie clips to axis).
                p1 = TDS.points[:, idx[1]]
                dir = TDS.manifoldDirection[:, m]
                p2 = p1 - L * dir
                p3 = p1 + L * dir
                lines!(ax, [p2[1], p3[1]], [p2[2], p3[2]];
                       color=color, linewidth=linewidth)
            end
        end
    end
    return
end


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

"""
    TropicalPhasePlane(F, G, ulim=nothing, vlim=nothing, showLabels=false;
                       kwargs...)

Recreation of the MATLAB `TropicalPhasePlane` using CairoMakie.

Draws the tropical phase plane: regions, tropical points, nullcline curves,
nullcline points (equilibria marked), and optional labels.

Returns the Makie `Figure`.
"""
function TropicalPhasePlane(F, G, ulim=nothing, vlim=nothing,
                            showLabels=false; kwargs...)
    F = _as_matrix(F)
    G = _as_matrix(G)

    TDS = TropicalDynamicalSystem(F, G)
    TDS_F = TropicalDynamicalSystem(F, zeros(Float64, 0, 4))
    TDS_G = TropicalDynamicalSystem(zeros(Float64, 0, 4), G)

    fig = Figure()
    ax = Axis(fig[1, 1])

    # ---- limits ----
    points = hcat(TDS.points, TDS.nullclinePoints,
                  TDS_F.points, TDS_G.points)
    ulim, vlim = get_limits(points, ulim, vlim, TDS)
    xlims!(ax, ulim[1], ulim[2])
    ylims!(ax, vlim[1], vlim[2])

    # ---- styling ----
    colors = PHASE_COLORS
    mixedcolors = PHASE_MIXED
    lineColor = PHASE_LINE_COLOR
    markerSize = PHASE_MARKER_SIZE
    fontSize = PHASE_FONT_SIZE

    nA = 0

    # ## Plot regions
    polygons = get_polygon_vertices(TDS, ulim, vlim)
    for i in 1:TDS.nI
        j = TDS.equalDegreeIndex[i]
        if j != 0 && j < i
            continue
        end
        poly = polygons.vertices[i]
        if size(poly, 2) > 2
            d = TDS.flowVectors[:, i]

            c1 = d[1] > 0 ? colors[1] : colors[2]
            c2 = d[2] > 0 ? colors[3] : colors[4]
            if d[2] == 0
                c = c1
            elseif d[1] == 0
                c = c2
            else
                c = (0.95, 0.95, 0.95)
                if d[1] < 0 && d[2] < 0
                    c = mixedcolors[1]
                elseif d[1] < 0 && d[2] > 0
                    c = mixedcolors[2]
                elseif d[1] > 0 && d[2] < 0
                    c = mixedcolors[3]
                elseif d[1] > 0 && d[2] > 0
                    c = mixedcolors[4]
                end
            end

            poly!(ax, poly[1, :], poly[2, :]; color=c)

            # centroid + flow arrow
            C = _polygon_centroid(poly)
            nA += 1
            arrows!(ax, [C[1]], [C[2]], [d[1]], [d[2]];
                   tipwidth=0.06, tiplength=0.18, shaftwidth=0.04, color=(0.0, 0.0, 0.0))

            if showLabels
                text!(ax, string(i); position=(C[1], C[2]), fontsize=fontSize,
                      color=(0.0, 0.0, 0.0))
            end
        end
    end

    ## Tropical curve (full system)
    _tropical_curve!(ax, TDS, ulim, vlim; color=(0.0, 0.0, 0.0), linewidth=2.0)

    if TDS.nU != 0 && TDS.nV != 0
        _tropical_curve!(ax, TDS_G, ulim, vlim; color=(1.0, 0.0, 0.0), linewidth=1.0)
        _tropical_curve!(ax, TDS_F, ulim, vlim; color=(0.1, 0.4, 1.0), linewidth=1.0)
    end

    ## Plot individual tropical points
    for jj in 1:2
        TDS2 = jj == 1 ? TDS_F : TDS_G
        for i in 1:size(TDS2.points, 2)
            scatter!(ax, [TDS2.points[1, i]], [TDS2.points[2, i]];
                     color=lineColor, markersize=markerSize)
        end
    end

    ## Plot arrows and nullcline manifolds
    if TDS.nU != 0 && TDS.nV != 0
        for i in 1:(TDS.nI - 1)
            for j in (i + 1):TDS.nI
                lpm = TDS.pointMap[i, j, :]
                if !any(x -> x != 0, lpm)
                    continue
                end
                idx = lpm[lpm .!= 0]
                Q = TDS.points[:, idx]
                if size(Q, 2) < 1
                    continue
                end
                m = TDS.manifoldMap[i, j]
                type = TDS.manifoldType[i, j]
                manifoldFlow = m == 0 ? zeros(2) : TDS.manifoldDirection[:, m]

                if type == TDS_TRANSVERSAL_FILIPPOV
                    qmid = [sum(Q[1, :]) / length(Q[1, :]), sum(Q[2, :]) / length(Q[2, :])]
                    s = dot(manifoldFlow,
                            TDS.flowVectors[:, i] + TDS.flowVectors[:, j])
                    if s < 0
                        manifoldFlow = -manifoldFlow
                    end
                    nA += 1
                    arrows!(ax, [qmid[1]], [qmid[2]],
                            [manifoldFlow[1]], [manifoldFlow[2]];
                            tipwidth=0.06, tiplength=0.18, shaftwidth=0.04,
                            color=(0.0, 0.0, 0.0))

                elseif type == TDS_TRANSVERSAL_NULLCLINE ||
                       type == TDS_TANGENTIAL_NULLCLINE
                    direction = (i <= TDS.nU) + 1
                    if i <= TDS.nU
                        ks = TDS.nU + 1
                        ke = TDS.nI
                    else
                        ks = 1
                        ke = TDS.nU
                    end
                    K = ks:ke
                    nullclinePointIndices = TDS.nullclinePointMap[i, j]
                    nullclinePoints = isempty(nullclinePointIndices) ?
                                      zeros(2, 0) :
                                      TDS.nullclinePoints[:, nullclinePointIndices]

                    Q2 = isempty(nullclinePoints) ? Q :
                         hcat(Q[:, 1], nullclinePoints, Q[:, end])

                    for iq in 2:size(Q2, 2)
                        q1 = Q2[:, iq-1]
                        q2 = Q2[:, iq]
                        if all(abs.(q1 .- q2) .< TDS_TOL)
                            continue
                        end
                        P = hcat(q1, q2)
                        pmid = [sum(P[1, :]) / length(P[1, :]), sum(P[2, :]) / length(P[2, :])]
                        zp = TDS.alpha[K] .+ TDS.deg[K, :] * pmid
                        zmaxK = maximum(zp)
                        kmax = K[findall(abs.(zp .- zmaxK) .< TDS_TOL)]

                        dmax = isempty(kmax) ? zeros(2) :
                               TDS.flowVectors[direction, kmax]

                        if isempty(kmax) ||
                           (length(kmax) > 1 &&
                            any(dmax[1] .* dmax .< 0))
                            c = (1.0, 1.0, 1.0)
                            for jNP in 1:size(TDS.nullclinePoints, 2)
                                dq1 = q1 .- TDS.nullclinePoints[:, jNP]
                                dq2 = q2 .- TDS.nullclinePoints[:, jNP]
                                if all(abs.(dq1) .< TDS_TOL)
                                    # mark non-equilibrium (handled at draw time)
                                elseif all(abs.(dq2) .< TDS_TOL)
                                    # mark non-equilibrium
                                end
                            end
                        else
                            sign_d = sign(TDS.flowVectors[direction, kmax[1]])
                            if sign_d > 0
                                c = colors[1 + 2 * (direction - 1)]
                            elseif sign_d < 0
                                c = colors[2 + 2 * (direction - 1)]
                            else
                                c = lineColor
                            end
                            if type == TDS_TRANSVERSAL_NULLCLINE
                                manifoldFlow = sign_d * manifoldFlow[direction] *
                                               manifoldFlow
                            else
                                manifoldFlow = TDS.flowVectors[:, kmax[1]]
                            end
                            nA += 1
                            arrows!(ax, [pmid[1]], [pmid[2]],
                                    [manifoldFlow[1]], [manifoldFlow[2]];
                                    tipwidth=0.05, tiplength=0.14, shaftwidth=0.04,
                                    color=(0.0, 0.0, 0.0))
                            nA += 1
                            arrows!(ax, [pmid[1]], [pmid[2]],
                                    [manifoldFlow[1]], [manifoldFlow[2]];
                                    tipwidth=0.05, tiplength=0.14, shaftwidth=0.04,
                                    color=c)
                        end
                        lines!(ax, [q1[1], q2[1]], [q1[2], q2[2]];
                               color=lineColor, linewidth=4.0)
                        lines!(ax, [q1[1], q2[1]], [q1[2], q2[2]];
                               color=c, linewidth=2.0)
                    end
                end
            end
        end
    end

    ## Plot TDS tropical points
    for i in 1:size(TDS.points, 2)
        scatter!(ax, [TDS.points[1, i]], [TDS.points[2, i]];
                 color=lineColor, markersize=markerSize)
    end

    ## Plot nullcline points (equilibria vs regular)
    nE = 0
    for i in 1:size(TDS.nullclinePoints, 2)
        pt = TDS.nullclinePoints[:, i]
        if TDS.isEquilibrium[i] == 1
            nE += 1
            scatter!(ax, [pt[1]], [pt[2]];
                     color=(1.0, 0.0, 0.0), marker=:star,
                     markersize=markerSize + 2)
        else
            scatter!(ax, [pt[1]], [pt[2]];
                     color=lineColor, markersize=markerSize)
        end
    end

    ## Draw labels on top (already drawn per-region if showLabels)

    ## Set ticks at tropical points and nullcline points
    ticks = hcat(TDS.points, TDS.nullclinePoints, TDS_F.points,
                 TDS_G.points, hcat(ulim, vlim))
    ticks = round.(ticks * 100) ./ 100
    ax.xticks = unique(ticks[1, :])
    ax.yticks = unique(ticks[2, :])

    ## Apply extra axis keyword arguments
    for (k, v) in kwargs
        try
            setattribute!(ax, k, v)
        catch
            # ignore unsupported attributes
        end
    end

    return fig
end
