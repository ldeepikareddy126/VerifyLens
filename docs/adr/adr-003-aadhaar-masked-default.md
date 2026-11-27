# ADR-003: Aadhaar Masked by Default

## Context
Aadhaar numbers are sensitive personal identifiers under India's DPDP Act, 2023 and UIDAI guidance.

## Decision
Run full format and Verhoeff checksum validation in memory, then mask the first 8 digits (`XXXX XXXX 1234`) in API responses unless the authenticated caller holds the explicit `aadhaar:unmask` scope.
