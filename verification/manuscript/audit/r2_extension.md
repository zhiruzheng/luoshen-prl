# A14 extension to the independent generation test

This additional R2 control is specified separately after examining the first two fresh R1/R4 blocks. The earlier same-seed regenerated data have partial exact feature overlap with the original event tables. The purpose is to obtain genuinely new A14 pseudo-data. No change is made to the original W and R1/R4 design, cuts, seeds, reference or block assignments.

Use all 20 fixed 180-GeV simulated nominal blocks from the first design. Use their original 2,000-event scale reserve. Add four 4,100-event A14 shards per block with the 66–116 GeV Z window. The generator and detector seed sequences start at 13,000,001 and 23,000,001. Use the first 16,000 passing A14 records, with 12,000 drawn in each block by the historical V3 mean-mass procedure for R2. Radius 0.376, no extra transport, 32,000 detector reads per estimator arm. Check against both the sampled finite-pool mean and the A14 mean in the other 19 blocks. Record any failed blocks. Never replace by outcome.

Blocks are disjoint within each regime. R1, R2 and R4 share the same simulated pool within each 180-GeV block, and the R4 background comes from the R1 cohort. A stacked number of wins is a descriptive total. It is not a binomial experiment with 60 independent trials. This control does not replicate the exact historical 210-GeV default-window signal.
