using Turing
using Distributions
using CSV
using DataFrames
using ReverseDiff

using GLMakie

include("/home/michael/3_labratory/makie_themes/everforest_makie.jl")

colors = theme.palette.color[]

set_theme!(theme_everforest_dark())
frame = CSV.read("radon.csv", DataFrame)

frame.floor = convert.(Int8, frame.floor) .+ 1
frame.county_index = frame.county_code .+ 1

county_counts = combine(groupby(frame, :county), nrow)

f = Figure()
ax = Axis(f[1,1], title = "Radon Activity")
hist!(
    frame.activity,
    color = colors[2],
    normalization = :pdf,
)
density!(
    frame.activity,
    color = :transparent,
    strokewidth = 3,
    strokecolor = colors[3],
)


f = Figure()
ax = Axis(f[1,1], title = "Density of log-radon")
hist!(
    frame.log_radon,
    color = colors[2],
    normalization = :pdf,
)
density!(
    frame.log_radon,
    color = :transparent,
    strokewidth = 3,
    strokecolor = colors[3],
)


f = Figure()
ax = Axis(f[1,1], title = "Density of log-radon")
for (i, g) in enumerate(groupby(frame, :floor))
    floor = g.floor[1] .== 1 ? "Basement" : "First Floor"
    println(floor)
    hist!(
        g.log_radon,
        color = (colors[i], 0.3),
        normalization = :pdf,
    )
    dens = density!(
        g.log_radon,
        color = :transparent,
        strokewidth = 3,
        strokecolor = colors[i],
        label = floor
    )
end
axislegend()


# County summaries
counties = combine(
    groupby(frame, [:county, :floor]), 
    :log_radon => mean => :log_radon_mean,
    nrow => :log_radon_count
)


f = Figure()
left_ax = Axis(f[1,1], title = "Log Radon Mean per County")
right_ax = Axis(f[1,2], title = "Number of observations")
boxplot!(left_ax, counties.floor, counties.log_radon_mean, color=colors[counties.floor])
boxplot!(right_ax, counties.floor, counties.log_radon_count, color=colors[counties.floor])


# Modeling ---------------------------------------------------------------------

@model function pooled(floor, log_radon)
    """
    Model 1.
    This model uses floor as the only explanatory variable, 'pooling' the 
    observations from all counties
    """
    α ~ filldist(Normal(0, 10), 2)
    σ ~ Exponential(1)
    μ = α[floor]
    log_radon ~ MvNormal(μ, σ * I)
end

chain = sample(pooled(frame.floor, frame.log_radon), NUTS(), 2000)

f = Figure()
ax = Axis(f[1,1], title = "Intercept estimates")
for (i, v) in enumerate(["α[1]", "α[2]"])
    floor = i == 1 ? "Basement" : "First Floor"
    samples = chain[v].data |> vec
    hist!(
        samples,
        color = (colors[i], 0.3),
        normalization = :pdf,
    )
    density!(
        samples,
        color = :transparent,
        strokewidth = 3,
        strokecolor = colors[i],
        label = floor,
    )
end
axislegend()


@model function unpooled(combo_index, log_radon, n_combos)
    """
    Model 2.
    This model doesn't pool at all, across any variable -- the index is a 
    combination of floor and county -- so each *combination* gets its own 
    intercept.
    """
    β ~ filldist(Normal(0, 10), n_combos)
    σ ~ Exponential(1)
    μ = β[combo_index]
    log_radon ~ MvNormal(μ, σ * I)
end


n_combos = maximum(frame.county_floor)

frame.county_floor = frame.county_code .* 2 .+ frame.floor
chain = sample(unpooled(frame.county_floor, frame.log_radon, n_combos), NUTS(), 2000)


f = Figure()
ax = Axis(f[1,1], title = "Unpooled estimates")
for i in 1:n_combos
    floor_type = mod1(i, length(colors))
    samples = chain["β[$i]"].data |> vec
    density!(
        samples,
        color = :transparent,
        strokewidth = 1,
        strokecolor = (colors[floor_type], 0.3),
    )
end

params = ["β[$i]" for i in 1:n_combos]
f = Figure(size = (600, 2400))
ax = Axis(f[1,1])
for (i, p) in enumerate(params)
    s = chain[p].data |> vec
    q = quantile(s, [0.025, 0.25, 0.5, 0.75, 0.975])
    rangebars!(ax, [i], [q[1]], [q[5]], color = (colors[1], 0.5), linewidth = 1)
    rangebars!(ax, [i], [q[2]], [q[4]], color = colors[1], linewidth = 4)
end


@model function partialpooling(county_index, log_radon, n_combos)
    """
    This model uses the county index to explain the variable along with a global
    intercept. So each county gets an intercept, and a global intercept. This 
    estimates county effects.
    """
    α ~ Normal(0, 10)
    τ ~ Exponential(1)
    σ ~ Exponential(1)

    α_county ~ filldist(Normal(0, τ), n_combos)

    μ = α .+ α_county[county_index] 
    log_radon ~ MvNormal(μ, σ * I)
end

chain = sample(partialpooling(frame.county_index, frame.log_radon, n_combos), NUTS(), 2000)

n_counties = maximum(frame.county_index)

f = Figure(size = (600, 2400))
ax = Axis(f[1,1], title = "Partial pooling county intercepts")
for i in 1:n_counties
    s = chain["α_county[$i]"].data |> vec
    q = quantile(s, [0.025, 0.25, 0.5, 0.75, 0.975])
    rangebars!(ax, [i], [q[1]], [q[5]], color = (colors[4], 0.5), linewidth = 1)
    rangebars!(ax, [i], [q[2]], [q[4]], color = colors[4], linewidth = 3)
end



@model function partialpoolingfloor(county_index, floor, log_radon, n_counties)
    """
    The effect of measurement floor greatly impacts the resulting measurement, 
    so we estimate their effects along with the county differences to remove the 
    'nusience variable' (floor)
    """
    β ~ filldist(Normal(0, 5), 2)

    τ ~ Exponential(1)
    α_county ~ filldist(Normal(0, τ), n_counties)

    σ ~ Exponential(1)
    μ = β[floor] .+ α_county[county_index] 
    log_radon ~ MvNormal(μ, σ * I)
end

n_counties = maximum(frame.county_index)

chains = sample(partialpoolingfloor(
    frame.county_index, 
    frame.floor, 
    frame.log_radon, 
    n_counties
), NUTS(0.75; adtype=AutoReverseDiff(true)), 2000)


f = Figure(size = (600, 2400))
ax = Axis(f[1,1], title = "Partial pooling county intercepts")
for i in 1:n_counties
    s = chain["α_county[$i]"].data |> vec
    q = quantile(s, [0.025, 0.25, 0.5, 0.75, 0.975])
    rangebars!(ax, [i], [q[1]], [q[5]], color = (colors[4], 0.5), linewidth = 1)
    rangebars!(ax, [i], [q[2]], [q[4]], color = colors[4], linewidth = 3)
end

