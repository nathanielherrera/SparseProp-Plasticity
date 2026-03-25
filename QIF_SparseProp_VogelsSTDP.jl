using DataStructures, RandomNumbers.Xorshifts, StatsBase, PyPlot,Random, SparseArrays

function qifnet(n, nstep, k, j0, ratewnt, τ, seedic, seednet)
    iext = τ * √k * j0 * ratewnt # iext given by balance equation
    ω = 2 * √iext # phase velocity QIF
    c = -j0 / √k * 2 / ω
    ϕth, ϕshift = π, 0.0# threshold for QIF
    rng = Xoroshiro128Plus(seedic) # init. random number generator
    # heterogeneous weights (Sparse Float64 matrix)
    J = -j0 / √k * sprand(Bool, n, n, k/(n-1))
    J = Float64.(J)

    # STDP Parameters
    τstdp = 20.0
    η = 0.001
    α = 0.12
    x_pre  = zeros(Float64, n)
    x_post = zeros(Float64, n)

    t_pre  = fill(0.0, n)
    t_post = fill(0.0, n)

    Ni = Int(round(0.2n))   # inhibitory neurons = 20%

    inh_presyn = [Int[] for _ in 1:n] # pre-synaptic inhibitory targets for each neuron
    for j = 1:Ni
        rows = findnz(J[:,j])[1]   # postsyn targets of inhibitory neuron j
        for i in rows
            push!(inh_presyn[i], j)
        end
    end
    @show typeof(inh_presyn)

    # initialize binary heap:
    ϕ = MutableBinaryHeap{Float64,DataStructures.FasterReverse}(2π * (0.5 .- rand(rng, n)))
    spikeidx = Int64[] #initialize time
    spiketimes = Float64[] # spike raster
    postidx = Array{Int64,1}(undef, k)

    for s = 1:nstep# main loop
        ϕmax, j = top_with_handle(ϕ)# get phase of next spiking neuron
        dϕ = ϕth - ϕmax - ϕshift# calculate next spike time
        ϕshift += dϕ # global shift to evolve network state

        Random.seed!(rng, j + seednet) # spiking neuron index is seed of rng
        sample!(rng, 1:n-1, postidx; replace = false)  # get receiving neuron index

        @inbounds for i = 1:k # avoid autapses
            postidx[i] >= j && (postidx[i] += 1)
        end
        
        ptc!(ϕ, postidx, ϕshift, j, J) # evaluate phase transition curve
        update!(ϕ, j, -π - ϕshift)   # reset spiking neuron

        # Pre-synaptic Update
        if j <= Ni
            for i in postidx
                Jij = J[i,j]
                Jij == 0.0 && continue

                # Lazy decay of post trace
                x_post[i] *= exp(-(ϕshift - t_post[i]) / τstdp)
                t_post[i] = ϕshift

                J[i,j] += clamp(η * (x_post[i] - α), -1.0, 0.0)
            end
            # Lazy decay of pre trace
            x_pre[j] *= exp(-(ϕshift - t_pre[j]) / τstdp)
            x_pre[j] += 1.0
            t_pre[j] = ϕshift
        end
        # Post-synaptic Update
        if j > Ni
            for kpre in inh_presyn[j]
                x_pre[kpre] *= exp(-(ϕshift - t_pre[kpre]) / τstdp)
                t_pre[kpre] = ϕshift
                J[j,kpre] += clamp(η * x_pre[kpre], -1.0, 0.0)
            end
            # Lazy decay of post trace
            x_post[j] *= exp(-(ϕshift - t_post[j]) / τstdp)
            x_post[j] += 1.0
            t_post[j] = ϕshift
        end

        push!(spiketimes, ϕshift) # store spike times
        push!(spikeidx, j) # store spiking neuron index
    end
    nstep / ϕshift / n / τ * ω, spikeidx, spiketimes * τ / ω# output: rate, spike times & indices 
end

function ptc!(ϕ, postid, ϕshift, j, J) # phase transition curve of QIF 
    @inbounds for i in postid
        cij = J[i, j]           # synaptic weight J_ij
        cij == 0.0 && continue  # skip if no synapse stored
        ϕ[i] = 2atan(tan((ϕ[i] + ϕshift)/2) + cij) - ϕshift
    end
end

# set parameters:
#n: # of neurons, k: synapses/neuron, j0: syn. strength, τ: membr. time const.
n, nstep, k, j0, ratewnt, τ, seedic, seednet = 10^5, 10^5, 100, 1, 1.0, 0.01, 1, 1
# quick run to compile code
@time qifnet(100, 1, 10, j0, ratewnt, τ, seedic, seednet);

# run & benchmark network with specified parameters
GC.gc()
@time rate, sidx, stimes = qifnet(n, nstep, k, j0, ratewnt, τ, seedic, seednet);

# plot spike raster
plot(stimes, sidx, ",k", ms = 0.1)
ylabel("Neuron Index", fontsize = 20)
xlabel("Time (s)", fontsize = 20)
tight_layout()
show()