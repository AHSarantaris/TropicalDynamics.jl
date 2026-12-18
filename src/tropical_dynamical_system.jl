# src/tropical_dynamical_system.jl
# Pure-Julia recreation of the MATLAB `TropicalDynamicalSystem` class.
#
# Port notes:
#   * All indexing is 1-based (Julia native).
#   * The MATLAB struct fields are preserved as struct field names so the
#     result can be inspected side-by-side with the MATLAB output.
#   * MATLAB's `isequal` on [alpha, m1, m2] is replaced by `isapprox` with
#     atol = 1e-12 for float-robustness.
#   * Helpers that were undefined in the MATLAB toolbox
#     (`simplifyTropicalPolynomial`, `subdivisionGraphData`, …) are reimplemented
#     here with best-effort semantics; see each function's docstring.



"""
    TropicalDynamicalSystem

Julia mirror of the MATLAB `TropicalDynamicalSystem` output structure.

Constructed by [`TropicalDynamicalSystem(F, G)`](@ref).

# Fields
- `delta::Vector{Float64}`   : monomial delta values, length nI
- `alpha::Vector{Float64}`   : monomial alpha values, length nI
- `deg::Matrix{Float64}`     : monomial degrees, nI x 2
- `nU::Int`                  : number of U monomials
- `nV::Int`                  : number of V monomials
- `nI::Int`                  : nU + nV
- `flowVectors::Matrix{Float64}`  : 2 x nI
- `equalDegreeIndex::Vector{Int}` : length nI, 0 = none
- `manifoldDirection::Matrix{Float64}` : 2 x nM
- `manifoldMap::Matrix{Int}`      : nI x nI
- `numEndpoints::Matrix{Int}`     : nI x nI
- `manifoldType::Matrix{Int}`     : nI x nI
- `points::Matrix{Float64}`       : 2 x nP (tropical points)
- `pointIndices::Matrix{Int}`     : 3 x nP
- `pointMap::Array{Int,3}`        : nI x nI x 2
- `nullclinePoints::Matrix{Float64}` : 2 x nNP
- `nullclinePointIndices::Matrix{Int}` : 4 x nNP
- `nullclinePointMap::Matrix{Vector{Int}}` : nI x nI
- `isEquilibrium::Vector{Int}`    : length nNP
"""
mutable struct TropicalDynamicalSystem
    delta::Vector{Float64}
    alpha::Vector{Float64}
    deg::Matrix{Float64}
    nU::Int
    nV::Int
    nI::Int
    flowVectors::Matrix{Float64}
    equalDegreeIndex::Vector{Int}
    manifoldDirection::Matrix{Float64}
    manifoldMap::Matrix{Int}
    numEndpoints::Matrix{Int}
    manifoldType::Matrix{Int}
    points::Matrix{Float64}
    pointIndices::Matrix{Int}
    pointMap::Array{Int,3}
    nullclinePoints::Matrix{Float64}
    nullclinePointIndices::Matrix{Int}
    nullclinePointMap::Matrix{Vector{Int}}
    isEquilibrium::Vector{Int}
end

# Manifold-type constants (mirror MATLAB TDS.CROSSING, etc.)
const TDS_CROSSING = 1
const TDS_TRANSVERSAL_FILIPPOV = 2
const TDS_TANGENTIAL_FILIPPOV = 3
const TDS_TRANSVERSAL_NULLCLINE = 4
const TDS_TANGENTIAL_NULLCLINE = 5

const TDS_TOL = 1e-12


# ---------------------------------------------------------------------------
# Small linear-algebra helpers (avoid declaring LinearAlgebra as a dep)
# ---------------------------------------------------------------------------

_det2(M::Matrix{Float64}) = M[1,1]*M[2,2] - M[1,2]*M[2,1]

function _det3(M::Matrix{Float64})
    return (M[1,1]*(M[2,2]*M[3,3] - M[2,3]*M[3,2])
            - M[1,2]*(M[2,1]*M[3,3] - M[2,3]*M[3,1])
            + M[1,3]*(M[2,1]*M[3,2] - M[2,2]*M[3,1]))
end

_norm(v::AbstractVector) = sqrt(sum(abs2, v))

function _cross3(u::AbstractVector, v::AbstractVector)
    return [u[2]*v[3] - u[3]*v[2],
            u[3]*v[1] - u[1]*v[3],
            u[1]*v[2] - u[2]*v[1]]
end

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

"""
    _as_matrix(P)

Coerce input `P` to a `Matrix{Float64}` with at least 4 columns.
An empty input becomes a `0 x 4` matrix (mirrors MATLAB `[]`).
"""
function _as_matrix(P)
    if isempty(P)
        return zeros(Float64, 0, 4)
    end
    M = Matrix{Float64}(P)
    if size(M, 2) < 4
        M = [M zeros(size(M, 1), 4 - size(M, 2))]
    end
    return M
end

"""
    simplify_tropical_polynomial(P)

Best-effort tropical-polynomial simplification.

`P` is a matrix whose rows are `[delta, alpha, m1, m2]`.  Exact duplicate
rows are removed and, for rows sharing the same degree `(m1, m2)`, only the
row with the smallest `alpha` is kept (the dominant monomial in a min-plus
tropical polynomial).
"""
function simplify_tropical_polynomial(P::Matrix{Float64})
    if iszero(size(P, 1))
        return P
    end
    perm = sortperm([(P[i, 3], P[i, 4], P[i, 2]) for i in 1:size(P, 1)])
    M = P[perm, :]
    keep = trues(size(M, 1))
    for i in 2:size(M, 1)
        if M[i, 3] == M[i-1, 3] && M[i, 4] == M[i-1, 4]
            keep[i] = false
        end
    end
    return M[keep, :]
end

simplify_tropical_polynomial(P) = simplify_tropical_polynomial(_as_matrix(P))

"""
    _subdivision_edges(deg, alpha)

Compute the edges of the regular subdivision of the lifted points
`(m1, m2)` with heights `alpha`, using Oscar's interface to Polymake.

Returns a `Vector{Tuple{Int,Int}}` of 1-based index pairs.  On any failure
(Oscar unavailable, non-regular input, …) returns an empty vector so the
caller can degrade gracefully.
"""
function _subdivision_edges(deg::Matrix{Float64}, alpha::Vector{Float64})
    nI = size(deg, 1)
    nI < 2 && return Tuple{Int,Int}[]
    try
        sop = Oscar.subdivision_of_points(deg, alpha)
        cells = Oscar.maximal_cells(sop)
        edges = Set{Tuple{Int,Int}}()
        for cell in cells
            c = collect(Int, cell)
            for a in 1:length(c)
                for b in (a + 1):length(c)
                    i, j = c[a], c[b]
                    if i > j
                        i, j = j, i
                    end
                    push!(edges, (i, j))
                end
            end
        end
        return collect(edges)
    catch
        return Tuple{Int,Int}[]
    end
end

# ---------------------------------------------------------------------------
# Main constructor
# ---------------------------------------------------------------------------

"""
    TropicalDynamicalSystem(F, G)

Build the tropical dynamical system from two tropical polynomials `F` and
`G`, each given as a matrix whose rows are `[delta, alpha, m1, m2]`.

Empty polynomials are allowed (`zeros(0, 4)` or `[]`).
"""
function TropicalDynamicalSystem(F, G)
    F = simplify_tropical_polynomial(F)
    G = simplify_tropical_polynomial(G)

    tol = TDS_TOL
    nU = size(F, 1)
    nV = size(G, 1)
    nI = nU + nV

    nM = 0      # number of manifold direction vectors
    nP = 0      # number of tropical points
    nNP = 0     # number of nullcline points

    delta = vcat(F[:, 1], G[:, 1])
    alpha = vcat(F[:, 2], G[:, 2])
    deg = vcat(F[:, 3:4], G[:, 3:4])

    flowVectors = zeros(2, nI)
    equalDegreeIndex = zeros(Int, nI)

    manifoldDirection = zeros(2, nI^3)  # safe upper bound: nM <= 3*binomial(nI,3) < nI^3
    manifoldMap = zeros(Int, nI, nI)
    numEndpoints = zeros(Int, nI, nI)
    manifoldType = zeros(Int, nI, nI)

    points = zeros(2, nI)
    pointIndices = zeros(Int, 3, nI)
    pointMap = zeros(Int, nI, nI, 2)

    nullclinePoints = zeros(2, nI)
    nullclinePointIndices = zeros(Int, 4, nI)
    nullclinePointMap = [Int[] for _ in 1:nI, _ in 1:nI]
    isEquilibrium = zeros(Int, nI)

    # Auxiliary matrix
    A = hcat(-deg, ones(nI, 1))  # nI x 3

    # ## Create flow vectors
    for i in 1:nI
        if i <= nU
            flowVectors[1, i] = delta[i]
            flowVectors[2, i] = 0.0
        else
            flowVectors[1, i] = 0.0
            flowVectors[2, i] = delta[i]
        end
    end
    for i in 1:nU
        for j in 1:nV
            J = j + nU
            if isapprox(F[i, 2], G[j, 2], atol=tol) &&
               isapprox(F[i, 3], G[j, 3], atol=tol) &&
               isapprox(F[i, 4], G[j, 4], atol=tol)
                equalDegreeIndex[i] = J
                equalDegreeIndex[J] = i
                flowVectors[:, i] = flowVectors[:, i] + flowVectors[:, J]
                flowVectors[:, J] = flowVectors[:, i]
            end
        end
    end

    # ## Find tropical points
    for i in 1:(nI - 2)
        for j in (i + 1):(nI - 1)
            for k in (j + 1):nI
                I = [i, j, k]
                if abs(_det3(A[I, :])) < tol
                    continue
                end
                p = A[I, :] \ alpha[I]
                zmax = maximum(deg * p[1:2] .+ alpha)
                if nI == 3 || p[3] + tol > zmax
                    nP += 1
                    pointIndices[:, nP] = I
                    points[1, nP] = p[1]
                    points[2, nP] = p[2]
                    IP = [1 2; 1 3; 2 3]
                    for m in 1:3
                        iP = I[IP[m, 1]]
                        jP = I[IP[m, 2]]
                        if numEndpoints[iP, jP] == 1 &&
                           all(abs.(p[1:2] .- points[:, pointMap[iP, jP, 1]]) .< tol)
                            continue
                            # The endpoint has already been added for this manifold.
                        elseif numEndpoints[iP, jP] == 2
                            if all(abs.(diff(points[:, pointMap[iP, jP, :]], dims=2)) .< tol)
                                numEndpoints[iP, jP] -= 1
                                numEndpoints[jP, iP] = numEndpoints[iP, jP]
                            else
                                continue
                            end
                        end
                        numEndpoints[iP, jP] += 1
                        pointMap[iP, jP, numEndpoints[iP, jP]] = nP
                    end
                end
            end
        end
    end
    points = points[:, 1:nP]
    pointIndices = pointIndices[:, 1:nP]

    # ## Tropical manifolds
    for i in 1:(nI - 1)
        for j in (i + 1):nI
            if equalDegreeIndex[j] == i     # Manifold has already been determined
                continue
            end

            if nP == 0   # Tropical curve has no vertices
                edges = _subdivision_edges(deg, alpha)
                pi = [deg[i, :]; alpha[i]]
                pj = [deg[j, :]; alpha[j]]
                w_ij = pj - pi
                hasEdge = false
                for (a, b) in edges
                    if (a == i && b == j) || (a == j && b == i)
                        hasEdge = true
                        break
                    end
                end
                if hasEdge
                    nM += 1
                    manifoldDirection[1, nM] = -w_ij[2]
                    manifoldDirection[2, nM] = w_ij[1]
                    manifoldMap[i, j] = nM
                    manifoldMap[j, i] = nM
                else
                    continue
                end
            else   #
                iP = pointMap[i, j, 1]
                if iP == 0
                    continue
                end
                I = pointIndices[:, iP]
                for m in 1:3
                    nM += 1
                    iV = I[mod(m, 3) + 1]
                    jV = I[mod(m + 1, 3) + 1]
                    r = _det3(A[I, :]) * _cross3(A[iV, :], A[jV, :])
                    nrm = _norm(r[1:2])
                    if nrm > 0
                        manifoldDirection[1, nM] = r[1] / nrm
                        manifoldDirection[2, nM] = r[2] / nrm
                    else
                        manifoldDirection[1, nM] = r[1]
                        manifoldDirection[2, nM] = r[2]
                    end
                    manifoldMap[iV, jV] = nM
                    manifoldMap[jV, iV] = nM
                end
            end

            # ## Determine manifold type
            d_i = flowVectors[:, i]
            d_j = flowVectors[:, j]
            rot90 = [0 -1; 1 0]
            n_ij = rot90 * manifoldDirection[:, manifoldMap[i, j]]
            classifier = dot(d_i, n_ij) * dot(d_j, n_ij)
            direction = (i <= nU) + 1

            if classifier > tol || (abs(classifier) < tol && delta[i] * delta[j] > 0)
                manifoldType[i, j] = TDS_CROSSING
            elseif abs(_det2(hcat(d_i, d_j))) > tol
                if abs(classifier) < tol
                    manifoldType[i, j] = TDS_TANGENTIAL_FILIPPOV
                else
                    manifoldType[i, j] = TDS_TRANSVERSAL_FILIPPOV
                end
            else
                if abs(classifier) < tol
                    manifoldType[i, j] = TDS_TANGENTIAL_NULLCLINE
                else
                    manifoldType[i, j] = TDS_TRANSVERSAL_NULLCLINE
                end

                if i <= nU
                    k_start = nU + 1
                    k_end = nI
                else
                    k_start = 1
                    k_end = nU
                end

                # Find nullcline points
                distances = Float64[]
                for k in k_start:(k_end - 1)
                    for l in (k + 1):k_end
                        # F_i = F_j & F_k = F_l
                        B = vcat(diff(deg[[i, j], :], dims=1),
                                 diff(deg[[k, l], :], dims=1))
                        b = vcat(diff(alpha[[j, i]]), diff(alpha[[l, k]]))
                        if abs(_det2(B)) < tol
                            continue
                        end
                        p = B \ b

                        if numEndpoints[i, j] == 2
                            Q = points[:, pointMap[i, j, :]]
                            qmin = minimum(Q, dims=2)
                            qmax = maximum(Q, dims=2)
                            pqmin = p .- qmin
                            pqmax = p .- qmax
                            if dot(pqmin, pqmax) > tol
                                # Point is outside the endpoints
                                continue
                            end
                        elseif numEndpoints[i, j] == 1
                            q = points[:, pointMap[i, j, 1]]
                            rp = p .- q
                            rq = manifoldDirection[:, manifoldMap[i, j]]
                            if dot(rp, rq) < -tol
                                # Point is outside the half line
                                continue
                            end
                        else
                            continue
                        end

                        TmaxK = maximum(deg[k_start:k_end, :] * p .+ alpha[k_start:k_end])
                        TmaxI = maximum(deg * p .+ alpha)
                        pk3 = dot(deg[k, :], p) + alpha[k]
                        pi3 = dot(deg[i, :], p) + alpha[i]
                        if pk3 + tol >= TmaxK && pi3 + tol >= TmaxI
                            nNP += 1
                            nullclinePoints[1, nNP] = p[1]
                            nullclinePoints[2, nNP] = p[2]
                            nullclinePointIndices[:, nNP] = [i, j, k, l]
                            push!(nullclinePointMap[i, j], nNP)
                            isEquilibrium[nNP] = (delta[k] * delta[l] < 0) ? 1 : 0
                            push!(distances, _norm(p - points[:, pointMap[i, j, 1]]))
                        end
                    end
                end

                if !isempty(distances)
                    id = sortperm(distances)
                    nullclinePointMap[i, j] = nullclinePointMap[i, j][id]
                end
            end
        end
    end

    # ## Clean up
    nullclinePoints = nullclinePoints[:, 1:nNP]
    nullclinePointIndices = nullclinePointIndices[:, 1:nNP]
    isEquilibrium = isEquilibrium[1:nNP]
    manifoldDirection = manifoldDirection[:, 1:nM]

    return TropicalDynamicalSystem(
        delta, alpha, deg, nU, nV, nI,
        flowVectors, equalDegreeIndex,
        manifoldDirection, manifoldMap, numEndpoints, manifoldType,
        points, pointIndices, pointMap,
        nullclinePoints, nullclinePointIndices, nullclinePointMap, isEquilibrium,
    )
end
