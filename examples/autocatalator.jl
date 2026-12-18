using Oscar
using TropicalDynamics
# using CairoMakie
using GLMakie

R, (a, b, mu, epsilon) =
    polynomial_ring(QQ, ["a", "b", "mu", "epsilon"])

f = epsilon*(mu - a - a*b^2)
g = -b + a + a*b^2

J = [derivative(f, a) derivative(f, b);
     derivative(g, a) derivative(g, b)]

@show J
@show groebner_basis(ideal(R, [f, g]))

F = [1 -1+0.25 -1 0; -1 -1 0 0; -1 -1 0 2];
G = [-1 0 0 0; 1 0 1 -1; 1 0 1 1];
TDS = TropicalDynamicalSystem(F, G);

fig = TropicalPhasePlane(F, G, [-1.5, 1], [-1.5,1], false);
display(fig);
GLMakie.save("examples/autocatalator.png", fig);