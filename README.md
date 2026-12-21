# tls-sentinel

Zero-decryption TLS traffic anomaly detection in Python built on a composable Pipes & Filters (`Source | Stage | Sink`) streaming architecture. Combines raw binary `.pcap`/`.pcapng` and JA3/JA4 extraction, unsupervised PyTorch autoencoders, and tamper-evident cryptographically signed audit logs.

> **Status:** Phase 0 complete — Pipes & Filters dataflow engine, domain exceptions, CLI entry point, and unit test suite.
