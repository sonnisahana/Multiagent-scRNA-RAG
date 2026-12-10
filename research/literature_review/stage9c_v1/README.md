# Stage 9C real-publication verifier validation

This directory records a controlled positive verification case for a narrowly scoped claim: PMID 36697445 reported using 50 principal components in the PBMC Scanpy workflow described in PMC9876931 paragraph `Par64`.

The verifier separately checks:

1. Publication identity against the independently acquired PubMed snapshot and pinned digest.
2. Original PMC source-document integrity.
3. Exact passage bytes, hash, and location.
4. Parameter value and PBMC applicability.

The evidence record is explicitly marked `claim_scope: reported_use`, `supports_optimality: false`, and `supports_resolution_0_8: false`. A `verified_support` outcome means only that the narrow reported-use claim is supported. It is not proof that 50 PCs is optimal, that resolution 0.8 is supported, that RAG improves clustering, or that the workflow generalizes to other datasets.

The original PubMed and PMC files remain unchanged in `../stage9b/original_sources/`. No real-data benchmark was run.
