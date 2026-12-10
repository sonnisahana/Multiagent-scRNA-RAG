# Stage 10B reviewed-evidence integration

This bundle records an offline production-path check in which `ParameterAgent`
automatically retrieved the reviewed Stage 9C record and `VerifierAgent`
authenticated it. No `Claim` was manually constructed for the operational
check.

The reviewed-evidence retriever is deterministic and separate from the existing
FAISS discovery corpus. Retrieval does not confer trust: the verifier still
checks the independently pinned bibliography snapshot, source-document hash,
exact passage and location, identifiers, numeric value, tissue, and applicable
context.

The accepted claim is scoped to `reported_use`. It records that PMID 36697445
reported using 50 PCs in the specified PBMC workflow. It is not evidence that
50 PCs is recommended or optimal. The verified claim therefore leaves the
trusted `n_pcs` unchanged.

No clustering, annotation, benchmark, network acquisition, FAISS rebuild, Git
commit, or Git push was performed.
