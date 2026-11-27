# ADR-004: Stateless In-Memory Processing

## Context
Persisting uploaded identity scans creates compliance liability and storage overhead.

## Decision
Decode all images and PDFs strictly in memory (`np.frombuffer`, PyMuPDF pixmaps), disable container swap and core dumps, mount rootfs read-only, and log only an allowlisted set of non-PII operational metadata.
