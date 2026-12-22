# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a vulnerability

Please report vulnerabilities via **GitHub Security Advisories** (preferred)
or open a minimal-reproduction issue at
<https://github.com/Gravity-3d/xgboost-infer>. Do not disclose exploitable
details publicly until a fix is available.

## Scope notes

* The crate parses **untrusted model JSON defensively**: malformed, truncated,
  or adversarial dumps are reported as `xgboost_infer::Error`, never panic.
  The parser has been fuzzed with a seeded mutation battery over real fixture
  dumps.
* The current release contains **no `unsafe` code**. The C ABI (cdylib/staticlib)
  exposed by an `ffi` module, when present, is the crate's only unsafe surface
  and any issue there should be reported here first.
* The crate performs **no network access, no telemetry, and no filesystem
  writes**; the only I/O is reading the model file you pass to
  `Model::from_file`.