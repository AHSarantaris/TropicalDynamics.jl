# To test:
# julia --project=.
# using TropicalDynamics

module TropicalDynamics

using Oscar
using CairoMakie

include("tropical_dynamical_system.jl")
include("tropical_phase_plane.jl")

export TropicalDynamicalSystem, TropicalPhasePlane, example
export TDS_CROSSING, TDS_TRANSVERSAL_FILIPPOV, TDS_TANGENTIAL_FILIPPOV
export TDS_TRANSVERSAL_NULLCLINE, TDS_TANGENTIAL_NULLCLINE

example() = "Hello from TropicalDynamics"

end
