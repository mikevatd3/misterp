using Turing
using Distributions
using DataFrames
using GLMakie
using LibPQ
using ReverseDiff

include("/home/michael/3_labratory/makie_themes/everforest_makie.jl")
theme = theme_everforest_dark()
set_theme!(theme)
colors = theme.palette.color[]

q = """
SELECT
    dense_rank() OVER (ORDER BY das.neighborhood) AS neighborhood,
    das.neighborhood AS neighborhood_name,
    (spc.grantee_prediction = 1)::INT AS grantee_prediction,
    (spc.grantor_prediction = 1)::INT AS grantor_prediction,
    avg_parcel_price
FROM
    detroit_assessors_sales das
    JOIN sales_party_categories spc ON das.sale_id = spc.sale_id
    JOIN assessors_sales_avg app ON das.sale_id = app.sale_id
        AND das.parcel_id = app.parcel_id
    JOIN parcel_file pf ON das.parcel_id = pf.parcel_id
WHERE
    das.sale_date >= DATE '2025-01-01'
    AND das.sale_date <= DATE '2025-12-31'
    AND avg_parcel_price > 100
    AND property_class_code = '401'
    AND is_improved > 0
    AND grantor <> 'DETROIT LAND BANK AUTHORITY';
"""

conn = LibPQ.Connection("dbname=michael host=localhost port=5432")
frame = execute(conn, q) |> DataFrame
close(conn)

frame.avg_parcel_price = convert.(Float64, frame.avg_parcel_price)
frame.log_parcel_price = log.(frame.avg_parcel_price)

frame.party_arrangement = (frame.grantor_prediction .* 2 .+ frame.grantee_prediction) .+ 1

f = Figure()
ax = Axis(f[1,1], title = "Density of log parcel price")
for (i, g) in enumerate(groupby(frame, [:party_arrangement]))
    floor = "Grantor $(g.grantor_prediction[1]) -> Grantee $(g.grantee_prediction[1])"
    hist!(
        g.log_parcel_price,
        color = (colors[i], 0.3),
        normalization = :pdf,
    )
    dens = density!(
        g.log_parcel_price,
        color = :transparent,
        strokewidth = 3,
        strokecolor = colors[i],
        label = floor
    )
end
axislegend()


@model function partialpooling(neighborhood, party_arrangement, log_parcel_price)
    n = length(neighborhood)
    K = convert(Int64, maximum(neighborhood))
    J = 4 # Number of party arrangements
    
    # The hierarchical to 'shrink back' for neighborhoods with small sample sizes
    α_μ ~ Normal(11, 3)
    α_σ ~ truncated(Normal(0, 1); lower=0.01)

    α ~ filldist(Normal(α_μ, α_σ), K)
    σ ~ Exponential(1)

    # The investors type (individual - individual) is baseline
    β ~ filldist(Normal(0, 1), J - 1)
    
    for i in 1:n
        party_effect = party_arrangement[i] == 1 ? 0.0 : β[party_arrangement[i] - 1]
        log_parcel_price[i] ~ Normal(α[neighborhood[i]], σ)
    end
end


chains = sample(
    partialpooling(
        frame.neighborhood,
        frame.party_arrangement,
        frame.log_parcel_price,
    ), 
    # NUTS(; adtype=AutoReverseDiff(true)), 
    NUTS(1000, 0.95; adtype=AutoReverseDiff(true)),
    MCMCThreads(),
    1000,
    4
)

neighborhood_summary = sort(
    combine(
        groupby(frame, :neighborhood), 
        :log_parcel_price => median => :median_parcel_price,
    ),
    :median_parcel_price
)

neighborhood_summary[end-10:end-5, :]

# 1.  Brush Park
# 2.  Joesph Berry Sub
# 3.  Detroit Golf
# 4.  Palmer Woods
# 5.  Indian Village
# 6.  TechTown -- one sale
# 7.  North Corktown -- one sale
# 8.  Sherwood Forest
# 9.  University District -- lots of sales too
# 10. Midtown -- one sale

