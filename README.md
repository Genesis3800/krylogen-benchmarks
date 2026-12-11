# krylogen-benchmarks

The pre-registered protocol of a measurement study:
**Start regimes, start-up phases and billing accuracy of scale-to-zero image-model serving on a serverless GPU platform**
(RunPod Serverless, four open-weight image models, A40 and L40S GPUs).

## Files

| File | What it is | SHA-256 |
|---|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | v1.0, the confirmatory protocol, frozen on 2026-12-11 before any confirmatory run (arms E2, E3 and E4) | `179f613c0d9f05f09c41e307a1c6ac82b2e0785d8f9ac886584f622c78592e94` |
| [`protocol-v0.5/PROTOCOL.md`](protocol-v0.5/PROTOCOL.md) | v0.5, the version under which the first calibration run (E0) ran | `668a7567c4fad93e1e6e20719f30a032672b270421b46326edd0f34b60ce884f` |

Section 7's "Confirmatory" subsection, which holds the confirmatory analysis (C1, C2 and the gap backstop rule), is the same in both files. Its SHA-256, taken from its heading line up to the next line that starts with `### `, is `e8957de14db61c71642acaa94ab4e7a0a58f3440104e48025084c0615a150045`. Every run records this hash when it starts.

To check a file: `shasum -a 256 PROTOCOL.md`.

## Status

The pilot is done: one calibration run (E0) and two pilot runs (E1). The confirmatory runs E2 to E4 follow this freeze. Section 10 of the protocol lists the pilot amendments and the freeze decisions. The protocol's Status asks for the frozen file to be deposited on Zenodo or OSF, or for the tag to be pushed; this GitHub release is the deposit instead. Deviations after the freeze, this one included, are recorded in the study's `DEVIATIONS.md`, which will be published with the results when the study is complete.

## Licence

The repository's `LICENSE` (MIT) was added when the repository was created. Protocol section 9 lists the licences of the study's own code, text and data as still to be chosen; they are settled when the results are published.

## Author

Priyank Gupta. The study was designed and its harness written with AI assistance (Claude, by Anthropic), and since protocol v0.7 an AI assistant operates the runs under the author's standing approval (protocol section 5.1).
