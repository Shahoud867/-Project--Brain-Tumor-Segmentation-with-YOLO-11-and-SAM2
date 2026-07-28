# Security Policy

## Supported versions

This project is pre-1.0 and does not yet maintain parallel release branches. Security fixes
are applied to the latest commit on `main`.

| Version | Supported |
|---------|-----------|
| main    | ✅ |

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, use GitHub's private vulnerability reporting: go to the repository's **Security**
tab → **Report a vulnerability**. If that's unavailable, open a regular issue asking a
maintainer to open a private channel — do not include exploit details in that initial issue.

Please include:

- A description of the vulnerability and its potential impact
- Steps to reproduce, or a proof-of-concept if available
- Any suggested mitigation, if you have one

We'll acknowledge reports within 5 business days.

## Scope notes specific to this project

- This project trains and runs machine learning models locally/in CI; it does not expose a
  network service by default (the optional Gradio demo does — treat it as a local/dev tool,
  not something to expose directly to the internet without your own authentication layer).
- Dataset downloads (`tumorseg.data.download.download_dataset`) refuse non-HTTPS URLs and
  support SHA-256 checksum verification — always supply `expected_sha256` for untrusted
  sources.
- No credentials, API keys, or secrets should ever be committed to this repository. See
  `.gitignore` for excluded patterns (`.env`, etc).
